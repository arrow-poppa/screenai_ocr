#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Generate derived-metadata-only JSON manifests for the Phase 2 Android bench APK.

Never embeds or copies Google model files or binaries. Only writes:
  - model_hashes.json: CIPD package/instance metadata + SHA-256 & byte size of
    the 15 Base + Jpan files (computed ephemerally on the CI runner).
  - page-hashes: per-page SHA-256 of PerformOCR output bytes from mac-arm64 and
    linux-arm64 using the exact same Base + Jpan model subset the phone downloads.
  - merge-pages: merges gen_spike_pages.py manifest.json with mac/linux hashes.
"""
import os
import sys

# Avoid shadowing stdlib modules (e.g. tools/inspect.py vs stdlib inspect).
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]

import argparse
import ctypes
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

BASE_FILES = [
    "aksara/aksara_page_layout_analysis_rpn_gro_2024_q4.binarypb",
    "gocr/gocr_models/detection/gocr_group_rpn_text_detection_config_2024_q4_chrome.binarypb",
    "gocr/gocr_models/detection/gocr_group_rpn_text_detection_model_2024_q4.tflite",
    "gocr/gocr_models/gocr_line_recognition_omni_mobile_chrome_multiscript_2024_q4.binarypb",
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/gocr_mobile_und.tflite",
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/gocr_mobile_und_config.pb",
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/gocr_mobile_und_label_map.pb",
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/tflite_langid.tflite",
    "gocr/layout/cluster_sort/model_v2.tflite",
]

JPAN_FILES = [
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/jpan_fst_config.pb",
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/hanijpan.tflite",
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/hanijpan_label_map.pb",
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/jpan_lm.fst",
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/jpan_lm.syms",
    "gocr/gocr_models/line_recognition_mobile_convnext320_omni/hanijpan_prior.pb",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_model_hashes(args):
    model_dir = Path(args.model_dir)
    entries = []
    for set_name, rel_list in (("base", BASE_FILES), ("jpan", JPAN_FILES)):
        for rel in rel_list:
            p = model_dir / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing required model file: {p}")
            entries.append({
                "set": set_name,
                "zip_path": f"resources/{rel}",
                "rel_path": rel,
                "size": p.stat().st_size,
                "sha256": sha256_file(p),
            })

    out = {
        "cipd_package": args.cipd_package,
        "cipd_version": args.cipd_version,
        "cipd_instance": args.cipd_instance,
        "total_bytes": sum(e["size"] for e in entries),
        "files": entries,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {len(entries)} model hashes ({out['total_bytes']} bytes) to {args.out}")


class SkBitmap(ctypes.Structure):
    _fields_ = [
        ("pixel_ref", ctypes.c_void_p),
        ("pixels", ctypes.c_void_p),
        ("row_bytes", ctypes.c_size_t),
        ("color_space", ctypes.c_void_p),
        ("color_type", ctypes.c_int32),
        ("alpha_type", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
    ]


def cmd_page_hashes(args):
    from PIL import Image

    model_dir = Path(args.model_dir)
    manifest_path = Path(args.pages_manifest)
    manifest = json.loads(manifest_path.read_text())
    pages_dir = manifest_path.parent

    # Stage ONLY Base + Jpan files so output matches the exact file set on the phone.
    with tempfile.TemporaryDirectory(prefix="screenai_base_jpan_") as tmp:
        subset_dir = Path(tmp)
        for rel in BASE_FILES + JPAN_FILES:
            src = model_dir / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing model file: {src}")
            dst = subset_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src.resolve(), dst)

        os.environ["SCREENAI_SHARED_MODEL"] = "1"
        os.environ["SCREENAI_SHARED_WEIGHTS_CACHE"] = "1"

        lib = ctypes.CDLL(str(Path(args.our_lib).resolve()))
        SIZE_FN = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_char_p)
        CONTENT_FN = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p)

        def get_size(rel_b: bytes) -> int:
            p = subset_dir / rel_b.decode("utf-8")
            return p.stat().st_size if p.is_file() else 0

        def get_content(rel_b: bytes, size: int, buf_ptr) -> None:
            p = subset_dir / rel_b.decode("utf-8")
            if p.is_file():
                data = p.read_bytes()
                ctypes.memmove(buf_ptr, data, min(len(data), size))

        size_cb = SIZE_FN(get_size)
        content_cb = CONTENT_FN(get_content)

        lib.SetFileContentFunctions.argtypes = [SIZE_FN, CONTENT_FN]
        lib.SetFileContentFunctions.restype = None
        lib.InitOCRUsingCallback.argtypes = []
        lib.InitOCRUsingCallback.restype = ctypes.c_bool
        lib.SetOCRLightMode.argtypes = [ctypes.c_bool]
        lib.SetOCRLightMode.restype = None
        lib.PerformOCR.argtypes = [ctypes.POINTER(SkBitmap), ctypes.POINTER(ctypes.c_uint32)]
        lib.PerformOCR.restype = ctypes.c_void_p
        lib.FreeLibraryAllocatedCharArray.argtypes = [ctypes.c_void_p]
        lib.FreeLibraryAllocatedCharArray.restype = None
        lib.UninitializeOCR.argtypes = []
        lib.UninitializeOCR.restype = None

        lib.SetFileContentFunctions(size_cb, content_cb)
        if not lib.InitOCRUsingCallback():
            raise RuntimeError("InitOCRUsingCallback failed")
        lib.SetOCRLightMode(False)

        hashes = {}
        for page in manifest["pages"]:
            fname = page["file"]
            img = Image.open(pages_dir / fname).convert("RGBA")
            w, h = img.size
            raw = img.tobytes()
            buf = ctypes.create_string_buffer(raw, len(raw))
            bm = SkBitmap(
                pixel_ref=None,
                pixels=ctypes.addressof(buf),
                row_bytes=w * 4,
                color_space=None,
                color_type=4,  # kRGBA_8888
                alpha_type=1,
                width=w,
                height=h,
            )
            out_len = ctypes.c_uint32(0)
            ptr = lib.PerformOCR(ctypes.byref(bm), ctypes.byref(out_len))
            if not ptr:
                raise RuntimeError(f"PerformOCR returned NULL on {fname}")
            try:
                out_bytes = ctypes.string_at(ptr, out_len.value)
            finally:
                lib.FreeLibraryAllocatedCharArray(ptr)
            hashes[fname] = {
                "sha256": hashlib.sha256(out_bytes).hexdigest(),
                "bytes": len(out_bytes),
            }

        lib.UninitializeOCR()

    result = {
        "arch": args.arch_label,
        "model_set": "base+jpan",
        "pages": hashes,
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {len(hashes)} page hashes for {args.arch_label} to {args.out}")


def cmd_merge_pages(args):
    manifest = json.loads(Path(args.pages_manifest).read_text())
    mac = json.loads(Path(args.mac_hashes).read_text())["pages"]
    linux = json.loads(Path(args.linux_hashes).read_text())["pages"]

    merged_pages = []
    for p in manifest["pages"]:
        fname = p["file"]
        merged_pages.append({
            "file": fname,
            "category": p.get("category", ""),
            "script": p.get("script", ""),
            "width": p.get("width", 0),
            "height": p.get("height", 0),
            "ground_truth": p.get("ground_truth", ""),
            "mac_arm64_sha256": mac[fname]["sha256"],
            "mac_arm64_bytes": mac[fname]["bytes"],
            "linux_arm64_sha256": linux[fname]["sha256"],
            "linux_arm64_bytes": linux[fname]["bytes"],
        })

    out = {
        "page_count": len(merged_pages),
        "pages": merged_pages,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"Merged {len(merged_pages)} pages into {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mh = sub.add_parser("model-hashes")
    p_mh.add_argument("--model-dir", required=True)
    p_mh.add_argument("--cipd-package", default="chromium/third_party/screen-ai/linux")
    p_mh.add_argument("--cipd-version", default="version:153.05")
    p_mh.add_argument("--cipd-instance", required=True)
    p_mh.add_argument("--out", required=True)
    p_mh.set_defaults(func=cmd_model_hashes)

    p_ph = sub.add_parser("page-hashes")
    p_ph.add_argument("--our-lib", required=True)
    p_ph.add_argument("--model-dir", required=True)
    p_ph.add_argument("--pages-manifest", required=True)
    p_ph.add_argument("--arch-label", required=True)
    p_ph.add_argument("--out", required=True)
    p_ph.set_defaults(func=cmd_page_hashes)

    p_mp = sub.add_parser("merge-pages")
    p_mp.add_argument("--pages-manifest", required=True)
    p_mp.add_argument("--mac-hashes", required=True)
    p_mp.add_argument("--linux-hashes", required=True)
    p_mp.add_argument("--out", required=True)
    p_mp.set_defaults(func=cmd_merge_pages)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
