// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Chimahon chimahon-local-ocr (GPL-3.0).
package com.google.android.libraries.lens.ondevice.nativeapi;

import android.content.Context;
import android.graphics.Bitmap;
import android.util.Log;

import java.nio.charset.StandardCharsets;

public class OnDeviceEngineNativeApi {

    private static final String TAG = "LENS_OCR";
    private static final String MODULE_ID = "lens_ondevice_engine_play_ml_module";
    private static final int ENGINE_TYPE_MEDIAPIPE = 12;

    private long nativeHandle;

    private static native long nativeCreateForMultiSplits(
            Context context, byte[] initProto, long registryHandle, String moduleId);
    private native void nativeDestroyForMultiSplits(long handle);
    private native byte[] nativeSendRequestForMultiSplits(
            long handle, byte[] requestProto);
    private native byte[] nativeSendRequestWithBitmapForMultiSplits(
            long handle, byte[] requestProto, Bitmap bitmap);

    public void init(Context context, LodeSplitRegistry registry, String modelRootDir) {
        byte[] proto = buildInitProto(modelRootDir);
        long result = nativeCreateForMultiSplits(
                context, proto, registry.getNativeHandle(), MODULE_ID);
        if (result == 0) {
            Log.e(TAG, "nativeCreateForMultiSplits returned 0");
        }
        this.nativeHandle = result;
    }

    public byte[] sendRequest(byte[] requestProto, Bitmap bitmap) {
        if (nativeHandle == 0) return null;
        return nativeSendRequestWithBitmapForMultiSplits(nativeHandle, requestProto, bitmap);
    }

    public void destroy() {
        if (nativeHandle != 0) {
            nativeDestroyForMultiSplits(nativeHandle);
            nativeHandle = 0;
        }
    }

    public long getNativeHandle() {
        return nativeHandle;
    }

    private static byte[] buildInitProto(String modelRootDir) {
        String root = modelRootDir.endsWith("/") ? modelRootDir : (modelRootDir + "/");
        byte[] modBytes = MODULE_ID.getBytes(StandardCharsets.UTF_8);
        byte[] mediaPipeConfigBytes = (root + "lots_multiscript_v8_runner_patched.binarypb")
                .getBytes(StandardCharsets.UTF_8);
        byte[] copiedAssetRootBytes = root.getBytes(StandardCharsets.UTF_8);

        byte[] ldhjj = encodeBytes(2, modBytes);
        byte[] ldhjs = encodeBytes(1, ldhjj);
        byte[] lfska = encodeBytes(5, ldhjs);

        byte[] assetDirectoryConfig = concat(
                encodeBytes(1, copiedAssetRootBytes),
                encodeBytes(2, modBytes));
        byte[] mediaPipeConfig = concat(
                encodeBytes(1, mediaPipeConfigBytes),
                encodeBytes(14, assetDirectoryConfig));

        byte[] field2 = new byte[]{(byte) 0x12, (byte) 0x00};
        byte[] field5 = encodeBytes(5, encodeVarintField(1, ENGINE_TYPE_MEDIAPIPE));

        return concat(
                field2,
                encodeBytes(4, lfska),
                field5,
                encodeBytes(12, mediaPipeConfig),
                encodeBytes(15, modBytes)
        );
    }

    private static byte[] encodeBytes(int field, byte[] data) {
        return concat(varint((field << 3) | 2), varint(data.length), data);
    }

    private static byte[] encodeVarintField(int field, int value) {
        return concat(varint(field << 3), varint(value));
    }

    private static byte[] varint(int v) {
        byte[] tmp = new byte[5];
        int n = 0;
        while (v > 0x7F) {
            tmp[n++] = (byte) ((v & 0x7F) | 0x80);
            v >>>= 7;
        }
        tmp[n++] = (byte) v;
        byte[] out = new byte[n];
        System.arraycopy(tmp, 0, out, 0, n);
        return out;
    }

    private static byte[] concat(byte[]... parts) {
        int len = 0;
        for (byte[] p : parts) len += p.length;
        byte[] out = new byte[len];
        int pos = 0;
        for (byte[] p : parts) {
            System.arraycopy(p, 0, out, pos, p.length);
            pos += p.length;
        }
        return out;
    }
}
