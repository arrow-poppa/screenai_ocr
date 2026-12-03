<!-- SPDX-License-Identifier: MPL-2.0 -->
# ScreenAI Android Bench App (`bench/android/`)

Minimal Android benchmark APK (`arm64-v8a`, `minSdk 28`, Kotlin + plain Views) for Stage 5F evaluation of ScreenAI (`libchromescreenai.so`), ML Kit Latin, Paddle ONNX, and optional SAF-imported LODE (`:lode-compare`, separate GPL-3.0 module).

## Debug Signing Key

`app/bench-debug.keystore` is a **public, non-secret bench-only debug keystore** using the standard public Android debug credentials (`storePassword=android`, `keyAlias=androiddebugkey`, `keyPassword=android`, `CN=Android Debug,O=Android,C=US`). It is committed solely so successive CI debug APKs can be installed over previous builds on test phones without wiping downloaded models in app-private storage. Never use it for release builds.
