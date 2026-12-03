#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Builds (or restores cached) open-source TensorFlow Lite 2.21.0 with the exact README pins
# and -ffp-contract=off for Linux (arm64 / amd64), macOS (arm64), or Android (arm64-v8a).
# Usage: tools/ci_build_tflite.sh <target> <tf_src_dir> <prebuilt_dir> [ndk_dir]
set -euo pipefail

TARGET="${1:?target required: linux-arm64 | linux-amd64 | mac-arm64 | android-arm64-v8a}"
TF_SRC_DIR="${2:?tf_src_dir required}"
PREBUILT_DIR="${3:?prebuilt_dir required}"
NDK_DIR="${4:-}"

TF_TAG="v2.21.0"
XNNPACK_REV="28d1fc6d908bc4d80920be989177b7eb1a4aebc8"
CPUINFO_REV="66ee79c038d70dad9f08705b2c9b3e58f6d8f512"
PTHREADPOOL_REV="15a6644ba1c45f1acc16ac1e883efc3e56c6bed2"
KLEIDIAI_REV="5147983e14600ce7f8a6583dc04ba07753ac54c4"

fetch_tarball() {
  local url="$1"
  local dest="$2"
  if [ -d "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null || true)" ]; then
    return 0
  fi
  mkdir -p "$dest"
  echo "Fetching $url -> $dest"
  curl -fsSL --retry 3 --retry-delay 5 "$url" | tar -xz --strip-components=1 -C "$dest"
}

# Always fetch TensorFlow source headers (needed when building screenai_ocr even on TFLite cache hit).
fetch_tarball "https://github.com/tensorflow/tensorflow/archive/refs/tags/${TF_TAG}.tar.gz" "$TF_SRC_DIR"

if [ -f "$PREBUILT_DIR/.complete" ]; then
  echo "TFLite prebuilt cache HIT at $PREBUILT_DIR"
  exit 0
fi

WORK="$(mktemp -d /tmp/tflite_deps.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

fetch_tarball "https://github.com/google/XNNPACK/archive/${XNNPACK_REV}.tar.gz" "$WORK/xnnpack"
fetch_tarball "https://github.com/pytorch/cpuinfo/archive/${CPUINFO_REV}.tar.gz" "$WORK/cpuinfo"
fetch_tarball "https://github.com/google/pthreadpool/archive/${PTHREADPOOL_REV}.tar.gz" "$WORK/pthreadpool"
fetch_tarball "https://github.com/ARM-software/kleidiai/archive/${KLEIDIAI_REV}.tar.gz" "$WORK/kleidiai"

BUILD_DIR="$WORK/build"
CMAKE_ARGS=(
  -S "$TF_SRC_DIR/tensorflow/lite"
  -B "$BUILD_DIR"
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DCMAKE_C_FLAGS="-ffp-contract=off"
  -DCMAKE_CXX_FLAGS="-ffp-contract=off"
  -DTENSORFLOW_SOURCE_DIR="$TF_SRC_DIR"
  -DTFLITE_ENABLE_XNNPACK=ON
  "-DFETCHCONTENT_SOURCE_DIR_XNNPACK=$WORK/xnnpack"
  "-DCPUINFO_SOURCE_DIR=$WORK/cpuinfo"
  "-DPTHREADPOOL_SOURCE_DIR=$WORK/pthreadpool"
  "-DKLEIDIAI_SOURCE_DIR=$WORK/kleidiai"
)

case "$TARGET" in
  linux-arm64|linux-amd64|mac-arm64)
    CMAKE_ARGS+=(
      -DCMAKE_C_COMPILER=clang
      -DCMAKE_CXX_COMPILER=clang++
    )
    ;;
  android-arm64-v8a)
    if [ -z "$NDK_DIR" ] || [ ! -d "$NDK_DIR" ]; then
      echo "ERROR: valid NDK_DIR required for android-arm64-v8a" >&2
      exit 1
    fi
    FLATC_TAG=$(sed -n 's/.*GIT_TAG[[:space:]]\+\([^[:space:]]\+\).*/\1/p' \
      "$TF_SRC_DIR/tensorflow/lite/tools/cmake/modules/flatbuffers.cmake" | head -n 1)
    FLATC_TAG="${FLATC_TAG:-v25.9.23}"
    fetch_tarball "https://github.com/google/flatbuffers/archive/refs/tags/${FLATC_TAG}.tar.gz" "$WORK/flatbuffers-host"
    cmake -S "$WORK/flatbuffers-host" -B "$WORK/flatc-host-build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DFLATBUFFERS_BUILD_TESTS=OFF \
      -DFLATBUFFERS_BUILD_FLATLIB=OFF \
      -DFLATBUFFERS_BUILD_FLATHASH=OFF
    ninja -C "$WORK/flatc-host-build" flatc
    CMAKE_ARGS+=(
      "-DCMAKE_TOOLCHAIN_FILE=$NDK_DIR/build/cmake/android.toolchain.cmake"
      -DANDROID_ABI=arm64-v8a
      -DANDROID_PLATFORM=android-26
      -DANDROID_STL=c++_static
      -DTFLITE_ENABLE_NNAPI=OFF
      "-DTFLITE_HOST_TOOLS_DIR=$WORK/flatc-host-build"
    )
    ;;
  *)
    echo "Unknown target: $TARGET" >&2
    exit 1
    ;;
esac

echo "Configuring TFLite for $TARGET..."
cmake "${CMAKE_ARGS[@]}"
echo "Building tensorflow-lite for $TARGET..."
ninja -C "$BUILD_DIR" tensorflow-lite

echo "Staging clean prebuilt TFLite artifacts into $PREBUILT_DIR..."
rm -rf "$PREBUILT_DIR"
python3 - "$BUILD_DIR" "$WORK" "$PREBUILT_DIR" <<'PY'
import os, re, shutil, sys
from pathlib import Path

build_dir = Path(sys.argv[1])
work_dir = Path(sys.argv[2])
out_dir = Path(sys.argv[3])

exclude_re = re.compile(r"(gtest|gmock|benchmark|tensorflow-src|testdata)")
lib_out = out_dir / "lib"
lib_out.mkdir(parents=True, exist_ok=True)
count = 0
for p in build_dir.rglob("*.a"):
    rel = p.relative_to(build_dir)
    if exclude_re.search(str(rel)):
        continue
    dst = lib_out / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dst)
    count += 1
assert count > 0, "No .a libraries found in TFLite build"
print(f"Staged {count} static archives")

fb_src = next((p for p in (build_dir / "flatbuffers/include", build_dir / "_deps/flatbuffers-src/include") if p.is_dir()), None)
assert fb_src is not None, "flatbuffers/include not found"
shutil.copytree(fb_src, out_dir / "flatbuffers/include")

absl_root = next((p for p in (build_dir / "abseil-cpp", build_dir / "_deps/abseil-cpp-src") if (p / "absl").is_dir()), None)
assert absl_root is not None, "abseil-cpp/absl not found"
for p in (absl_root / "absl").rglob("*"):
    if p.is_file() and p.suffix in (".h", ".inc"):
        rel = p.relative_to(absl_root)
        dst = out_dir / "abseil-cpp" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)

shutil.copytree(work_dir / "xnnpack/include", out_dir / "xnnpack/include")
shutil.copytree(work_dir / "pthreadpool/include", out_dir / "pthreadpool-source/include")
PY

touch "$PREBUILT_DIR/.complete"
echo "Staged TFLite prebuilt size:"
du -sh "$PREBUILT_DIR"
