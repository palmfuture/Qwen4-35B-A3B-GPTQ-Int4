#!/usr/bin/env bash
# Build the custom sm_86 CUDA and C++ extensions inside vLLM Qwen4 image (CPU-only, no host nvcc needed)
# into patches/build/sm86_kernels/ (gitignored).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${1:-vllm/vllm-openai:qwen4-x86_64-cu132}"
SM_ARCH="${SM_ARCH:-sm_86}"
OUT="$HERE/build/sm86_kernels"

rm -rf "$OUT"
mkdir -p "$OUT"/{hc_w8,w8a16,ple_fast,mtp_sm86}
cp "$HERE/sm86_kernels/hc_w8/"*.py "$OUT/hc_w8/"
cp "$HERE/sm86_kernels/w8a16/"*.py "$OUT/w8a16/"
cp "$HERE/sm86_kernels/ple_fast/"*.py "$OUT/ple_fast/"
cp "$HERE/sm86_kernels/mtp_sm86/"*.py "$OUT/mtp_sm86/"

docker run --rm -i --user "$(id -u):$(id -g)" --entrypoint bash \
  -v "$HERE/sm86_kernels:/src:ro" -v "$OUT:/out" \
  "$IMAGE" -s -- "$SM_ARCH" << "EOF"
set -euo pipefail
SM_ARCH="$1"
PYINC=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"include\"))")
EXT=$(python3 -c "import sysconfig; print(sysconfig.get_config_var(\"EXT_SUFFIX\"))")
echo "Building sm86_kernels for $SM_ARCH (PYINC=$PYINC EXT=$EXT)..."
nvcc -O3 -arch="$SM_ARCH" --use_fast_math -Xcompiler -fPIC -shared -I"$PYINC" \
  /src/hc_w8/hc_w8_sm86_cuda.cu -o "/out/hc_w8/hc_w8_sm86_cuda$EXT"
nvcc -O3 -arch="$SM_ARCH" --use_fast_math -Xcompiler -fPIC -shared -I"$PYINC" \
  /src/w8a16/w8a16_sm86_cuda.cu -o "/out/w8a16/w8a16_sm86_cuda$EXT"
nvcc -O3 -arch="$SM_ARCH" --use_fast_math -Xcompiler -fPIC -shared -I"$PYINC" \
  /src/mtp_sm86/mtp_sm86_cuda.cu -o "/out/mtp_sm86/mtp_sm86_cuda$EXT"
g++ -O3 -std=c++17 -fPIC -shared -pthread -I"$PYINC" \
  /src/ple_fast/ple_fast_pread.cpp -o "/out/ple_fast/ple_fast_pread$EXT"
ls -lh /out/*/*.so
EOF
echo "built sm86_kernels OK: $OUT"
