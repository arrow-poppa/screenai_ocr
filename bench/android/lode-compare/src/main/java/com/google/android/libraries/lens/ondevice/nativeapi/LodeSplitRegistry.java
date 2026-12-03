// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Chimahon chimahon-local-ocr (GPL-3.0).
package com.google.android.libraries.lens.ondevice.nativeapi;

import android.util.Log;

import java.util.List;

public class LodeSplitRegistry {

    private static final String TAG = "LodeSplitRegistry";

    private volatile long nativeHandle;

    private native long nativeCreate();
    private native void nativeDestroy(long handle);
    private native void initializeOnDeviceSplitHandler(long handle, String moduleId);
    private native void initializePlayMlPackSplitHandler(long handle, String moduleId);

    public final synchronized long getNativeHandle() {
        return this.nativeHandle;
    }

    public final synchronized void destroy() {
        if (this.nativeHandle != 0) {
            nativeDestroy(this.nativeHandle);
            this.nativeHandle = 0L;
        }
    }

    public final synchronized void create() {
        if (this.nativeHandle != 0) return;
        this.nativeHandle = nativeCreate();
        if (this.nativeHandle == 0) {
            Log.w(TAG, "nativeCreate returned 0");
        }
    }

    public final synchronized void registerModules(List<String> modules) {
        if (this.nativeHandle == 0) {
            create();
        }
        for (String mod : modules) {
            if ("lens_ondevice_engine_play_ml_module".equals(mod)) {
                try {
                    initializePlayMlPackSplitHandler(this.nativeHandle, mod);
                } catch (Throwable t) {
                    Log.e(TAG, "initializePlayMlPackSplitHandler failed for " + mod, t);
                }
            } else if ("lens_ondevice_engine_feature_module".equals(mod)) {
                try {
                    initializeOnDeviceSplitHandler(this.nativeHandle, mod);
                } catch (Throwable t) {
                    Log.e(TAG, "initializeOnDeviceSplitHandler failed for " + mod, t);
                }
            }
        }
    }
}
