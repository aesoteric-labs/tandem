// Engram rows from the package files (engram_files.py): a host fetcher that
// serves the GPU's per-step row requests from mmap'd tables, so the tables
// live in the page cache / on NVMe instead of pinned RAM.
//
// Per layer a pinned block: hdr (i32: 0 request seq, 1 ack seq, 2 rows),
// req (i32 table rows), landing values (vb bytes/row) and scales (sb).
// The master thread polls every layer's request seq:
//   - Decode steps (< 1024 rows): dispatched to the low-latency spinning pool
//     (`n_thr` threads) so decode latency is untouched.
//   - Prefill steps (>= 1024 rows): valid (row_id, dst_idx) pairs are sorted
//     by ascending row_id (coalescing duplicate n-gram hashes and 4 KiB page
//     hits) and dispatched to a condition-variable-parked I/O pool
//     (`n_pf_thr` threads, 0% CPU during decode) to saturate NVMe/NRD IOPS.
//   - Optional background preload (+ best-effort mlock) of the small ~2.86 GiB
//     scale tables cuts cold Engram random disk IOPS in half.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr int kPrefillMinRows = 1024;
constexpr size_t kMaxPackedRows = (size_t)1 << 24;

struct Layer {
  const uint8_t* w = nullptr;   // values table (file mapping + data offset)
  const uint8_t* s = nullptr;   // scales table
  int64_t n_rows = 0;
  volatile int32_t* hdr = nullptr;
  const int32_t* req = nullptr;   // the hash ids are i32
  uint8_t* lv = nullptr;
  uint8_t* ls = nullptr;
  int32_t served = 0;
  void* maps[2] = {nullptr, nullptr};
  size_t map_len[2] = {0, 0};
  bool s_locked = false;
  void* s_lock_addr = nullptr;
  size_t s_lock_len = 0;
};

struct Fetch {
  std::vector<Layer> L;
  size_t vb = 0, sb = 0;
  int n_thr = 1;
  int n_pf_thr = 1;
  int preload_scales = 0;
  int lock_scales = 0;

  // current job
  const Layer* cur = nullptr;
  int rows = 0;

  // Decode spinning pool (low latency for small batches)
  std::atomic<uint64_t> gen{0};
  std::atomic<int> done{0};
  std::atomic<bool> stop{false};
  std::vector<std::thread> th;

  // Prefill condition-variable pool (high QD I/O, 0% CPU during decode)
  std::vector<uint64_t> pf_keys;
  std::vector<size_t> pf_bounds;
  std::mutex pf_mu;
  std::condition_variable pf_cv;
  std::condition_variable pf_done_cv;
  uint64_t pf_gen = 0;
  int pf_active = 0;
  int pf_done = 0;
  std::vector<std::thread> pf_th;

  std::thread master;
  std::thread preloader;
  std::atomic<uint64_t> n_req{0}, n_rows{0}, busy_ns{0}, max_ns{0};

  void part(int tid) {
    const Layer& l = *cur;
    long lo = (long)rows * tid / n_thr, hi = (long)rows * (tid + 1) / n_thr;
    for (long i = lo; i < hi; i++) {
      int64_t r = l.req[i];
      if (r < 0 || r >= l.n_rows) {
        memset(l.lv + i * vb, 0, vb);
        memset(l.ls + i * sb, 0, sb);
        continue;
      }
      memcpy(l.lv + i * vb, l.w + (size_t)r * vb, vb);
      memcpy(l.ls + i * sb, l.s + (size_t)r * sb, sb);
    }
  }

  void pf_part(int tid) {
    const Layer& l = *cur;
    size_t lo = pf_bounds[tid];
    size_t hi = pf_bounds[tid + 1];
    if (lo >= hi) return;
    uint64_t prev_r = UINT64_MAX;
    size_t prev_i = 0;
    for (size_t k = lo; k < hi; k++) {
      uint64_t key = pf_keys[k];
      uint64_t r = key >> 24;
      size_t i = (size_t)(key & 0xFFFFFFu);
      if (r == prev_r) {
        memcpy(l.lv + i * vb, l.lv + prev_i * vb, vb);
        memcpy(l.ls + i * sb, l.ls + prev_i * sb, sb);
      } else {
        memcpy(l.lv + i * vb, l.w + (size_t)r * vb, vb);
        memcpy(l.ls + i * sb, l.s + (size_t)r * sb, sb);
        prev_r = r;
        prev_i = i;
      }
    }
  }

  void worker(int tid) {
    uint64_t seen = 0;
    long idle = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      uint64_t g = gen.load(std::memory_order_acquire);
      if (g == seen) {
        if (++idle > 20000) std::this_thread::sleep_for(std::chrono::microseconds(20));
        else _mm_pause();
        continue;
      }
      idle = 0;
      seen = g;
      part(tid);
      done.fetch_add(1, std::memory_order_acq_rel);
    }
  }

  void pf_worker(int tid) {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(pf_mu);
        pf_cv.wait(lk, [&] { return pf_gen != seen || stop.load(std::memory_order_acquire); });
        if (stop.load(std::memory_order_acquire)) return;
        seen = pf_gen;
        if (tid >= pf_active) continue;
      }
      pf_part(tid);
      {
        std::lock_guard<std::mutex> lk(pf_mu);
        if (++pf_done == pf_active) pf_done_cv.notify_one();
      }
    }
  }

  void run_prefill_sorted(const Layer& l) {
    pf_keys.clear();
    pf_keys.reserve((size_t)rows);
    for (int i = 0; i < rows; i++) {
      int64_t r = l.req[i];
      if (r < 0 || r >= l.n_rows) {
        memset(l.lv + (size_t)i * vb, 0, vb);
        memset(l.ls + (size_t)i * sb, 0, sb);
      } else {
        pf_keys.push_back(((uint64_t)r << 24) | (uint64_t)i);
      }
    }
    const size_t n_valid = pf_keys.size();
    if (n_valid == 0) return;

    std::sort(pf_keys.begin(), pf_keys.end());

    int workers = std::min(n_pf_thr, (int)n_valid);
    if (workers < 1) workers = 1;
    pf_bounds.resize((size_t)workers + 1);
    pf_bounds[0] = 0;
    for (int t = 1; t < workers; t++) {
      size_t b = (n_valid * (size_t)t) / (size_t)workers;
      if (b < pf_bounds[t - 1]) b = pf_bounds[t - 1];
      // Keep equal-row runs together in the same worker to avoid cross-thread
      // duplicate faults on the same 4 KiB page.
      if (b > pf_bounds[t - 1] && b < n_valid) {
        uint64_t prev_r = pf_keys[b - 1] >> 24;
        while (b < n_valid && (pf_keys[b] >> 24) == prev_r) b++;
      }
      pf_bounds[t] = b;
    }
    pf_bounds[workers] = n_valid;

    if (workers == 1 || pf_th.empty()) {
      for (int t = 0; t < workers; t++) pf_part(t);
      return;
    }

    {
      std::lock_guard<std::mutex> lk(pf_mu);
      pf_active = workers;
      pf_done = 0;
      pf_gen++;
    }
    pf_cv.notify_all();
    {
      std::unique_lock<std::mutex> lk(pf_mu);
      pf_done_cv.wait(lk, [&] { return pf_done == pf_active || stop.load(std::memory_order_acquire); });
    }
  }

  void preload_loop() {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t chunk_bytes = 64u * 1024u * 1024u;
    volatile uint8_t sink = 0;
    for (auto& l : L) {
      if (stop.load(std::memory_order_acquire)) return;
      if (!l.s || l.n_rows <= 0 || sb == 0) continue;
      size_t sbytes = (size_t)l.n_rows * sb;
      uintptr_t start = (uintptr_t)l.s & ~(page - 1);
      uintptr_t end = ((uintptr_t)l.s + sbytes + page - 1) & ~(page - 1);
      size_t span = (size_t)(end - start);
      void* aligned = (void*)start;

      madvise(aligned, span, MADV_SEQUENTIAL);
      for (size_t off = 0; off < span; off += chunk_bytes) {
        if (stop.load(std::memory_order_acquire)) return;
        size_t lim = std::min(off + chunk_bytes, span);
        madvise((uint8_t*)aligned + off, lim - off, MADV_WILLNEED);
        uint8_t acc = 0;
        for (size_t p = off; p < lim; p += page) {
          acc ^= ((const uint8_t*)aligned)[p];
        }
        sink = acc;
      }
      madvise(aligned, span, MADV_RANDOM);
      if (lock_scales && !stop.load(std::memory_order_acquire)) {
        if (mlock(aligned, span) == 0) {
          l.s_locked = true;
          l.s_lock_addr = aligned;
          l.s_lock_len = span;
        }
      }
    }
    (void)sink;
  }

  void job(Layer& l, int32_t seq) {
    auto t0 = std::chrono::steady_clock::now();
    std::atomic_thread_fence(std::memory_order_acquire);
    cur = &l;
    rows = l.hdr[2];
    if (rows >= kPrefillMinRows && (size_t)rows < kMaxPackedRows) {
      run_prefill_sorted(l);
    } else {
      done.store(0, std::memory_order_relaxed);
      gen.fetch_add(1, std::memory_order_acq_rel);
      part(0);
      while (done.load(std::memory_order_acquire) < n_thr - 1) _mm_pause();
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    l.hdr[1] = seq;
    l.served = seq;
    uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
    n_req++;
    n_rows += rows;
    busy_ns += ns;
    if (ns > max_ns) max_ns = ns;
  }

  void master_loop() {
    long idle = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      bool any = false;
      for (auto& l : L) {
        int32_t s = l.hdr[0];
        if (s != l.served) { job(l, s); any = true; }
      }
      if (any) { idle = 0; continue; }
      if (++idle > 2000000) std::this_thread::sleep_for(std::chrono::microseconds(20));
      else _mm_pause();
    }
  }
};

const uint8_t* map_file(const char* path, int64_t off, Layer& l, int k) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) return nullptr;
  struct stat st;
  if (fstat(fd, &st) != 0) { close(fd); return nullptr; }
  void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return nullptr;
  madvise(p, (size_t)st.st_size, MADV_RANDOM);   // rows are scattered: no readahead
  l.maps[k] = p;
  l.map_len[k] = (size_t)st.st_size;
  return (const uint8_t*)p + off;
}

}  // namespace

extern "C" {

void* ef_create_v2(int n_layers, const char** wpath, const int64_t* woff,
                   const char** spath, const int64_t* soff, const int64_t* n_rows,
                   void** hdr, void** req, void** lv, void** ls, uint64_t vb,
                   uint64_t sb, int n_thr, int n_pf_thr,
                   int preload_scales, int lock_scales) {
  Fetch* f = new Fetch();
  f->vb = vb; f->sb = sb;
  f->n_thr = n_thr < 1 ? 1 : n_thr;
  f->n_pf_thr = n_pf_thr < f->n_thr ? f->n_thr : n_pf_thr;
  f->preload_scales = preload_scales ? 1 : 0;
  f->lock_scales = lock_scales ? 1 : 0;
  f->L.resize(n_layers);
  for (int i = 0; i < n_layers; i++) {
    Layer& l = f->L[i];
    l.w = map_file(wpath[i], woff[i], l, 0);
    l.s = map_file(spath[i], soff[i], l, 1);
    if (!l.w || !l.s) {
      for (auto& m : f->L)
        for (int k = 0; k < 2; k++)
          if (m.maps[k]) munmap(m.maps[k], m.map_len[k]);
      delete f;
      return nullptr;
    }
    l.n_rows = n_rows[i];
    l.hdr = (volatile int32_t*)hdr[i];
    l.req = (const int32_t*)req[i];
    l.lv = (uint8_t*)lv[i];
    l.ls = (uint8_t*)ls[i];
    l.served = l.hdr[0];
  }
  for (int t = 1; t < f->n_thr; t++) f->th.emplace_back(&Fetch::worker, f, t);
  if (f->n_pf_thr > 1) {
    for (int t = 0; t < f->n_pf_thr; t++) f->pf_th.emplace_back(&Fetch::pf_worker, f, t);
  }
  if (f->preload_scales) {
    f->preloader = std::thread(&Fetch::preload_loop, f);
  }
  f->master = std::thread(&Fetch::master_loop, f);
  return f;
}

// Backwards-compatible entry point.
void* ef_create(int n_layers, const char** wpath, const int64_t* woff,
                const char** spath, const int64_t* soff, const int64_t* n_rows,
                void** hdr, void** req, void** lv, void** ls, uint64_t vb,
                uint64_t sb, int n_thr) {
  return ef_create_v2(n_layers, wpath, woff, spath, soff, n_rows, hdr, req,
                      lv, ls, vb, sb, n_thr, n_thr, 0, 0);
}

void ef_stats(void* p, uint64_t* out) {
  Fetch* f = (Fetch*)p;
  out[0] = f->n_req; out[1] = f->n_rows; out[2] = f->busy_ns; out[3] = f->max_ns;
}

void ef_destroy(void* p) {
  Fetch* f = (Fetch*)p;
  f->stop.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(f->pf_mu);
    f->pf_cv.notify_all();
    f->pf_done_cv.notify_all();
  }
  if (f->preloader.joinable()) f->preloader.join();
  f->master.join();
  for (auto& t : f->th) t.join();
  for (auto& t : f->pf_th) t.join();
  for (auto& l : f->L) {
    if (l.s_locked && l.s_lock_addr) {
      munlock(l.s_lock_addr, l.s_lock_len);
    }
    for (int k = 0; k < 2; k++)
      if (l.maps[k]) munmap(l.maps[k], l.map_len[k]);
  }
  delete f;
}

}  // extern "C"
