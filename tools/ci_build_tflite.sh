#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Builds (or restores cached) open-source TensorFlow Lite 2.21.0 with the exact README pins
# and -ffp-contract=off for Linux (arm64 / amd64) or Android (arm64-v8a).
# Usage: tools/ci_build_tflite.sh <target> <tf_src_dir> <prebuilt_dir> [ndk_dir]
set -euo pipefail

TARGET="${1:?target required: linux-arm64 | linux-amd64 | android-arm64-v8a}"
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
  linux-arm64|linux-amd64)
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
    # Cross-compiling TFLite requires a host flatc binary matching TF 2.21.0's flatbuffers version.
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
mkdir -p "$PREBUILT_DIR/lib" "$PREBUILT_DIR/flatbuffers" "$PREBUILT_DIR/abseil-cpp" \
         "$PREBUILT_DIR/xnnpack" "$PREBUILT_DIR/pthreadpool-source"

# Copy all static archives (excluding test/benchmark libs), preserving relative paths.
(
  cd "$BUILD_DIR"
  find . -name '*.a' \
    ! -regex '.*\(gtest\|gmock\|benchmark\|tensorflow-src\|testdata\).*' \
    -exec cp --parents {} "$PREBUILT_DIR/lib/" \;
)

# Copy required open-source headers expected by cpp/CMakeLists.txt.
if [ -d "$BUILD_DIR/flatbuffers/include" ]; then
  cp -a "$BUILD_DIR/flatbuffers/include" "$PREBUILT_DIR/flatbuffers/"
elif [ -d "$BUILD_DIR/_deps/flatbuffers-src/include" ]; then
  cp -a "$BUILD_DIR/_deps/flatbuffers-src/include" "$PREBUILT_DIR/flatbuffers/"
else
  echo "ERROR: flatbuffers/include not found in $BUILD_DIR" >&2
  exit 1
fi

ABSL_SRC=""
if [ -d "$BUILD_DIR/abseil-cpp/absl" ]; then
  ABSL_SRC="$BUILD_DIR/abseil-cpp"
elif [ -d "$BUILD_DIR/_deps/abseil-cpp-src/absl" ]; then
  ABSL_SRC="$BUILD_DIR/_deps/abseil-cpp-src"
else
  echo "ERROR: abseil-cpp/absl not found in $BUILD_DIR" >&2
  exit 1
fi
(
  cd "$ABSL_SRC"
  find absl -type f \( -name '*.h' -o -name '*.inc' \) -exec cp --parents {} "$PREBUILT_DIR/abseil-cpp/" \;
)

cp -a "$WORK/xnnpack/include" "$PREBUILT_DIR/xnnpack/"
cp -a "$WORK/pthreadpool/include" "$PREBUILT_DIR/pthreadpool-source/"

touch "$PREBUILT_DIR/.complete"
echo "Staged TFLite prebuilt size:"
du -sh "$PREBUILT_DIR"
