#!/usr/bin/env bash

export QNN_SDK_ROOT="$HOME/qcom/qairt/qairt/2.45.0.260326"
export ANDROID_NDK_ROOT="$HOME/qcom/ndk_extracted/android-ndk-r26c"
EXEC_QNN_SDK="$HOME/miniconda3/envs/staxpose-android/lib/python3.10/site-packages/executorch/backends/qualcomm/sdk"

mkdir -p "$HOME/qcom/runtime"
ln -sf "$EXEC_QNN_SDK/libcxx-14.0.0/libc++.so.1.0"    "$HOME/qcom/runtime/libc++.so.1"
ln -sf "$EXEC_QNN_SDK/libcxx-14.0.0/libc++abi.so.1.0" "$HOME/qcom/runtime/libc++abi.so.1"
ln -sf "$EXEC_QNN_SDK/libcxx-14.0.0/libunwind.so.1"   "$HOME/qcom/runtime/libunwind.so.1"

export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:$HOME/qcom/runtime:${LD_LIBRARY_PATH:-}"
export PATH="$HOME/android-tools/platform-tools:$PATH"

export STAXPOSE_ANDROID_PYTHON="$HOME/miniconda3/envs/staxpose-android/bin/python"

echo "QNN_SDK_ROOT=$QNN_SDK_ROOT"
echo "ANDROID_NDK_ROOT=$ANDROID_NDK_ROOT"
echo "STAXPOSE_ANDROID_PYTHON=$STAXPOSE_ANDROID_PYTHON"
which adb
