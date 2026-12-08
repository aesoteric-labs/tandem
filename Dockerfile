FROM docker.io/vllm/vllm-openai:v0.31.0@sha256:c1c9f6fd5c109ba7f0546a59f5b2f15fb87f64c77782e90a27b648b42a8e67c3

ARG TANDEM_REVISION=unknown
LABEL org.opencontainers.image.source="https://github.com/aesoteric-labs/tandem" \
      org.opencontainers.image.revision="${TANDEM_REVISION}"

COPY . /opt/tandem-src

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
RUN python3 -c 'from importlib.metadata import version; assert version("vllm")=="0.31.0" and version("flashinfer-python")=="0.7.0.post1"' && \
    mkdir -p /opt/tandem/bin && ln -s /usr/bin/python3.12 /opt/tandem/bin/python && \
    export HERE=/opt/tandem-src/tools SRC=/opt/tandem-src/engine PREFIX=/opt/tandem VPY=/usr/bin/python3.12 FI_VER=0.7.0.post1 CUBINS=/opt/tandem-src/cubins CUDA_HOME=/usr/local/cuda NOLINK=1 DG_SO=/opt/tandem-src/deps/deepgemm/_C.cpython-312-x86_64-linux-gnu.so && \
    export SP="$(python3 -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')" && \
    say() { echo "[tandem image] $*"; } && die() { echo "$*" >&2; exit 1; } && \
    source <(sed -n '/^# ---- 3[.]/,$p' /opt/tandem-src/tools/install_tandem.sh)

# SM86 fast attention/indexer defaults (gated inside kernels to SM86; safe no-op on SM90/SM100/SM120).
ENV TANDEM_SM86_PREFILL_INDEX=1 \
    TANDEM_SM86_PAGED_INDEX=1 \
    TANDEM_SM86_FAST_PAGED=1 \
    TANDEM_SM86_FAST_MLA=1 \
    TANDEM_SM86_FAST_MLA_DECODE=1 \
    TANDEM_SM86_CANDIDATE_INDEX=1

ENTRYPOINT ["/opt/tandem/bin/tandem-serve"]
