#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Phase 2 CI experiment driver & derived-metadata-only manifest generator.

Never embeds or copies Google model files or binaries. Only writes derived metadata:
  - model-hashes: enumerates EVERY recognizer in pinned 153.05 from multipass config,
    computes SHA-256 & byte size of Base + every script pack, reports "download all" size.
  - page-hashes: per-page SHA-256 of PerformOCR output bytes from mac-arm64 and linux-arm64.
  - merge-pages: merges gen_spike_pages.py manifest.json with mac/linux hashes.
  - rec-batch-exp: measures SCREENAI_REC_BATCH in (8, 4, 2, 1) — und first-pass RSS,
    peak RSS, ms/page on Latin pages (linux-arm64), and byte-identity on 96 testdata/
    images (mac-arm64).
  - allowlist-gate: proves SCREENAI_ENABLED_SCRIPTS with all files present produces
    byte-identical PerformOCR output to having only those packs physically present.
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
import subprocess
import tempfile
from pathlib import Path

MODEL_ROOT = "gocr/gocr_models/"
REC_MODEL_DIR = "gocr/gocr_models/line_recognition_mobile_convnext320_omni/"
MULTIPASS_CONFIG = "gocr/gocr_models/gocr_line_recognition_omni_mobile_chrome_multiscript_2024_q4.binarypb"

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


def iter_pb_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag = 0
        shift = 0
        while True:
            b = buf[pos]
            pos += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        field = tag >> 3
        wire = tag & 7
        if wire == 0:
            val = 0
            shift = 0
            while True:
                b = buf[pos]
                pos += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            yield field, wire, val
        elif wire == 1:
            yield field, wire, buf[pos : pos + 8]
            pos += 8
        elif wire == 2:
            length = 0
            shift = 0
            while True:
                b = buf[pos]
                pos += 1
                length |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            yield field, wire, buf[pos : pos + length]
            pos += length
        elif wire == 5:
            yield field, wire, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def enumerate_all_scripts(model_dir: Path) -> tuple[str, dict[str, list[str]]]:
    """Parse multipass config and return (default_key, {script_key: [rel_paths...]})."""
    raw = (model_dir / MULTIPASS_CONFIG).read_bytes()
    inner = b""
    for f, w, v in iter_pb_fields(raw):
        if f == 2 and w == 2:
            inner = v

    config_files: dict[str, str] = {}
    default_key = "und"
    for f, w, v in iter_pb_fields(inner):
        if f == 1 and w == 2:
            key, cfg_file = "", ""
            for ef, ew, ev in iter_pb_fields(v):
                if ef == 1 and ew == 2:
                    key = ev.decode("utf-8")
                elif ef == 2 and ew == 2:
                    for vf, vw, vv in iter_pb_fields(ev):
                        if vf == 2 and vw == 2:
                            cfg_file = vv.decode("utf-8")
            if key and cfg_file:
                config_files[key] = cfg_file
        elif f == 2 and w == 2:
            for sf, sw, sv in iter_pb_fields(v):
                if sf == 3 and sw == 2:
                    default_key = sv.decode("utf-8")

    scripts: dict[str, list[str]] = {}
    for key, cfg_rel in sorted(config_files.items()):
        cfg_full_rel = MODEL_ROOT + cfg_rel
        files = [cfg_full_rel]
        cfg_bytes = (model_dir / cfg_full_rel).read_bytes()
        sub = b""
        for f, w, v in iter_pb_fields(cfg_bytes):
            if f == 2 and w == 2:
                for af, aw, av in iter_pb_fields(v):
                    if af == 2 and aw == 2:
                        sub = av
        model_path = ""
        label_map_path = ""
        lm_filename = ""
        lm_symbols = ""
        prior_path = ""
        for f, w, v in iter_pb_fields(sub):
            if f == 13 and w == 2:
                for tf, tw, tv in iter_pb_fields(v):
                    if tf == 3 and tw == 2:
                        for pf, pw, pv in iter_pb_fields(tv):
                            if pf == 1 and pw == 2:
                                model_path = pv.decode("utf-8")
            elif f == 14 and w == 2:
                label_map_path = v.decode("utf-8")
            elif f == 102 and w == 2:
                for df, dw, dv in iter_pb_fields(v):
                    if df == 9 and dw == 2:
                        prior_path = dv.decode("utf-8")
                    elif df == 1 and dw == 2:
                        for cf, cw, cv in iter_pb_fields(dv):
                            if cf == 1 and cw == 2:
                                for mf, mw, mv in iter_pb_fields(cv):
                                    if mf == 7 and mw == 2:
                                        for ff, fw, fv in iter_pb_fields(mv):
                                            if ff == 1 and fw == 2:
                                                lm_filename = fv.decode("utf-8")
                                            elif ff == 2 and fw == 2:
                                                lm_symbols = fv.decode("utf-8")
        for rel in (model_path, label_map_path, lm_filename, lm_symbols, prior_path):
            if rel:
                full = REC_MODEL_DIR + rel
                if full not in files:
                    files.append(full)
        scripts[key] = files
    return default_key, scripts


def cmd_model_hashes(args):
    model_dir = Path(args.model_dir)
    default_key, all_scripts = enumerate_all_scripts(model_dir)

    file_meta_cache: dict[str, dict] = {}

    def meta_for(rel: str) -> dict:
        if rel not in file_meta_cache:
            p = model_dir / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing model file: {p}")
            file_meta_cache[rel] = {
                "zip_path": f"resources/{rel}",
                "rel_path": rel,
                "size": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        return file_meta_cache[rel]

    base_entries = [meta_for(rel) for rel in BASE_FILES]
    base_set = set(BASE_FILES)
    base_bytes = sum(e["size"] for e in base_entries)

    scripts_out = {}
    for key, rels in sorted(all_scripts.items()):
        if key == default_key:
            continue
        entries = [meta_for(rel) for rel in rels if rel not in base_set]
        scripts_out[key] = {
            "file_count": len(entries),
            "total_bytes": sum(e["size"] for e in entries),
            "files": entries,
        }

    all_unique_bytes = sum(m["size"] for m in file_meta_cache.values())
    all_unique_count = len(file_meta_cache)

    # Check if any OCR files under gocr/ or aksara/ were not referenced by multipass/base
    disk_files = sorted(
        str(p.relative_to(model_dir))
        for sub in ("gocr", "aksara")
        if (model_dir / sub).exists()
        for p in (model_dir / sub).rglob("*")
        if p.is_file()
    )
    unreferenced = [r for r in disk_files if r not in file_meta_cache]

    out = {
        "cipd_package": args.cipd_package,
        "cipd_version": args.cipd_version,
        "cipd_instance": args.cipd_instance,
        "default_key": default_key,
        "base": {
            "file_count": len(base_entries),
            "total_bytes": base_bytes,
            "files": base_entries,
        },
        "scripts": scripts_out,
        "all_unique_file_count": all_unique_count,
        "all_unique_total_bytes": all_unique_bytes,
        "unreferenced_ocr_files": unreferenced,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")

    if args.md_out:
        lines = [
            "### Full Script Enumeration (Pinned `version:153.05`)",
            "",
            f"- **CIPD package:** `{args.cipd_package}` @ `{args.cipd_version}` (`{args.cipd_instance}`)",
            f"- **Base (required, covers Latin + `und` + layout + langid):** {len(base_entries)} files, **{base_bytes / 1048576:.2f} MiB** ({base_bytes:,} B)",
            f"- **Secondary scripts found:** {len(scripts_out)} (`{', '.join(sorted(scripts_out.keys()))}`)",
            f"- **Download ALL (deduplicated union):** {all_unique_count} files, **{all_unique_bytes / 1048576:.2f} MiB** ({all_unique_bytes:,} B)",
            f"- **Unreferenced files under `gocr/` + `aksara/`:** {len(unreferenced)}",
            "",
            "| Script | Files | Size (MiB) | Bytes |",
            "| --- | ---: | ---: | ---: |",
            f"| `base` (required, Latin) | {len(base_entries)} | {base_bytes / 1048576:.2f} | {base_bytes:,} |",
        ]
        for key, info in sorted(scripts_out.items()):
            lines.append(
                f"| `{key}` | {info['file_count']} | {info['total_bytes'] / 1048576:.2f} | {info['total_bytes']:,} |"
            )
        lines.append(
            f"| **ALL (deduplicated)** | **{all_unique_count}** | **{all_unique_bytes / 1048576:.2f}** | **{all_unique_bytes:,}** |"
        )
        Path(args.md_out).write_text("\n".join(lines) + "\n")

    print(
        f"Enumerated base + {len(scripts_out)} scripts -> {all_unique_count} unique files "
        f"({all_unique_bytes / 1048576:.2f} MiB), {len(unreferenced)} unreferenced."
    )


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


def run_ocr_on_images(
    lib_path: Path,
    model_dir: Path,
    images: list[Path],
    env_overrides: dict[str, str] | None = None,
) -> dict[str, bytes]:
    """Run PerformOCR in a fresh subprocess so env vars & global library state are clean."""
    helper = """
import ctypes, hashlib, json, os, sys
from pathlib import Path
from PIL import Image

lib_path = Path(sys.argv[1])
model_dir = Path(sys.argv[2])
img_paths = json.loads(sys.argv[3])
out_path = Path(sys.argv[4])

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

lib = ctypes.CDLL(str(lib_path.resolve()))
SIZE_FN = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_char_p)
CONTENT_FN = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p)

def get_size(rel_b):
    p = model_dir / rel_b.decode("utf-8")
    return p.stat().st_size if p.is_file() else 0

def get_content(rel_b, size, buf_ptr):
    p = model_dir / rel_b.decode("utf-8")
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
assert lib.InitOCRUsingCallback(), "InitOCRUsingCallback failed"
lib.SetOCRLightMode(False)

res = {}
for p_str in img_paths:
    p = Path(p_str)
    im = Image.open(p).convert("RGBA")
    w, h = im.size
    raw = im.tobytes()
    buf = ctypes.create_string_buffer(raw, len(raw))
    bm = SkBitmap(None, ctypes.addressof(buf), w * 4, None, 4, 1, w, h)
    out_len = ctypes.c_uint32(0)
    ptr = lib.PerformOCR(ctypes.byref(bm), ctypes.byref(out_len))
    assert ptr, f"PerformOCR returned NULL on {p}"
    try:
        out_bytes = ctypes.string_at(ptr, out_len.value)
    finally:
        lib.FreeLibraryAllocatedCharArray(ptr)
    res[p.name] = {"sha256": hashlib.sha256(out_bytes).hexdigest(), "bytes": len(out_bytes)}

lib.UninitializeOCR()
out_path.write_text(json.dumps(res))
"""
    env = os.environ.copy()
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_out = Path(tf.name)
    try:
        subprocess.run(
            [sys.executable, "-I", "-c", helper, str(lib_path), str(model_dir), json.dumps([str(p) for p in images]), str(tmp_out)],
            env=env,
            check=True,
        )
        return json.loads(tmp_out.read_text())
    finally:
        tmp_out.unlink(missing_ok=True)


def cmd_page_hashes(args):
    manifest_path = Path(args.pages_manifest)
    manifest = json.loads(manifest_path.read_text())
    pages_dir = manifest_path.parent
    img_paths = [pages_dir / p["file"] for p in manifest["pages"]]

    # Hash with all models present & enabled (default), AND with base-only (SCREENAI_ENABLED_SCRIPTS=NONE).
    all_hashes = run_ocr_on_images(
        Path(args.our_lib),
        Path(args.model_dir),
        img_paths,
        {"SCREENAI_SHARED_MODEL": "1", "SCREENAI_SHARED_WEIGHTS_CACHE": "1"},
    )
    base_hashes = run_ocr_on_images(
        Path(args.our_lib),
        Path(args.model_dir),
        img_paths,
        {
            "SCREENAI_SHARED_MODEL": "1",
            "SCREENAI_SHARED_WEIGHTS_CACHE": "1",
            "SCREENAI_ENABLED_SCRIPTS": "NONE",
        },
    )
    result = {
        "arch": args.arch_label,
        "pages": {
            fname: {
                "sha256": all_hashes[fname]["sha256"],
                "bytes": all_hashes[fname]["bytes"],
                "base_only_sha256": base_hashes[fname]["sha256"],
            }
            for fname in all_hashes
        },
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {len(result['pages'])} page hashes for {args.arch_label} to {args.out}")


def cmd_merge_pages(args):
    manifest = json.loads(Path(args.pages_manifest).read_text())
    mac_path = Path(args.mac_hashes) if args.mac_hashes else None
    mac = json.loads(mac_path.read_text())["pages"] if (mac_path and mac_path.is_file()) else {}
    linux = json.loads(Path(args.linux_hashes).read_text())["pages"]

    merged_pages = []
    for p in manifest["pages"]:
        fname = p["file"]
        mac_entry = mac.get(fname, {})
        merged_pages.append({
            "file": fname,
            "category": p.get("category", ""),
            "lang": p.get("lang", ""),
            "script": p.get("script", ""),
            "layout": p.get("layout", ""),
            "width": p.get("width", 0),
            "height": p.get("height", 0),
            "ground_truth": p.get("ground_truth", ""),
            "mac_arm64_sha256": mac_entry.get("sha256", ""),
            "mac_arm64_base_sha256": mac_entry.get("base_only_sha256", ""),
            "linux_arm64_sha256": linux[fname]["sha256"],
            "linux_arm64_base_sha256": linux[fname]["base_only_sha256"],
        })

    out = {"page_count": len(merged_pages), "has_mac_hashes": bool(mac), "pages": merged_pages}
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"Merged {len(merged_pages)} pages into {args.out} (has_mac_hashes={bool(mac)})")


def cmd_rec_batch_exp(args):
    batches = [8, 4, 2, 1]
    report = {"mode": args.mode, "batches": []}
    md = []

    if args.mode in ("mac-gate", "linux-gate"):
        testdata = sorted(Path(args.testdata_dir).rglob("*.png"))
        if args.mode == "mac-gate":
            ref_hashes = run_ocr_on_images(Path(args.orig_lib), Path(args.model_dir), testdata, {})
            ref_label = "Original (`mac-arm64`)"
            md.append("### `SCREENAI_REC_BATCH` Correctness Gate (`mac-arm64`, 96 `testdata/` images)")
        else:
            ref_hashes = run_ocr_on_images(
                Path(args.our_lib),
                Path(args.model_dir),
                testdata,
                {"SCREENAI_SHARED_MODEL": "1", "SCREENAI_SHARED_WEIGHTS_CACHE": "1", "SCREENAI_REC_BATCH": "8"},
            )
            ref_label = "Ours `batch=8` (`linux-arm64`)"
            md.append("### `SCREENAI_REC_BATCH` Self-Parity Gate (`linux-arm64`, 96 `testdata/` images)")
        md.append("")
        md.append(f"| `SCREENAI_REC_BATCH` | Byte-identical vs {ref_label} | Status |")
        md.append("| ---: | ---: | --- |")
        for b in batches:
            ours = run_ocr_on_images(
                Path(args.our_lib),
                Path(args.model_dir),
                testdata,
                {
                    "SCREENAI_SHARED_MODEL": "1",
                    "SCREENAI_SHARED_WEIGHTS_CACHE": "1",
                    "SCREENAI_REC_BATCH": str(b),
                },
            )
            matches = sum(1 for p in testdata if ours[p.name]["sha256"] == ref_hashes[p.name]["sha256"])
            ok = matches == len(testdata)
            report["batches"].append({"batch": b, "matches": matches, "total": len(testdata), "byte_identical": ok})
            md.append(f"| {b} | {matches}/{len(testdata)} | {'PASS' if ok else 'DIFF'} |")
    else:
        # linux-arm64 RSS + und first-pass breakdown + ms/page on European Latin pages (base-only).
        manifest_path = Path(args.pages_manifest)
        manifest = json.loads(manifest_path.read_text())
        pages_dir = manifest_path.parent
        latn_imgs = [str(pages_dir / Path(p).name) for p in manifest["euro"]["latn"]]
        md.append("### `SCREENAI_REC_BATCH` Memory & Speed (`linux-arm64`, 6 European Latin pages, `2t/2p shared=on`)")
        md.append("")
        md.append("| `SCREENAI_REC_BATCH` | Cold Init (ms) | Median ms/page | After Init RSS | `und` 1st-Pass RSS | Steady Peak RSS (VmHWM) |")
        md.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for b in batches:
            env = os.environ.copy()
            env.update({
                "SCREENAI_NUM_THREADS": "2",
                "SCREENAI_POOL_SIZE": "2",
                "SCREENAI_SHARED_MODEL": "1",
                "SCREENAI_SHARED_WEIGHTS_CACHE": "1",
                "SCREENAI_ENABLED_SCRIPTS": "NONE",
                "SCREENAI_MEM_BREAKDOWN": "1",
                "SCREENAI_REC_BATCH": str(b),
            })
            cmd = [
                str(Path(args.spike_bench).resolve()),
                str(args.model_dir),
                "0",
                "6",
                *latn_imgs,
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            bench_json = json.loads(proc.stdout)
            und_invoke_rss_kb = -1
            for line in proc.stderr.splitlines():
                if line.startswith("SCREENAI_MEM\tpass_after_invoke\tund\t"):
                    parts = line.split("\t")
                    if len(parts) >= 4:
                        und_invoke_rss_kb = max(und_invoke_rss_kb, int(parts[3]))
            init_ms = bench_json["cold_init_ms"]
            med_ms = bench_json["median_page_ms"]
            after_init_mb = bench_json["mem"]["after_init"]["vm_rss_kb"] / 1024.0
            und_mb = (und_invoke_rss_kb / 1024.0) if und_invoke_rss_kb > 0 else bench_json["mem"]["after_first_page"]["vm_rss_kb"] / 1024.0
            peak_mb = bench_json["mem"]["steady_state"]["vm_hwm_kb"] / 1024.0
            entry = {
                "batch": b,
                "cold_init_ms": init_ms,
                "median_ms": med_ms,
                "after_init_mb": round(after_init_mb, 1),
                "und_first_pass_mb": round(und_mb, 1),
                "peak_hwm_mb": round(peak_mb, 1),
            }
            report["batches"].append(entry)
            md.append(
                f"| {b} | {init_ms:.1f} | {med_ms:.1f} | {after_init_mb:.1f} MB | {und_mb:.1f} MB | {peak_mb:.1f} MB |"
            )

    Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
    Path(args.md_out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


def cmd_allowlist_gate(args):
    model_dir = Path(args.model_dir)
    manifest_path = Path(args.pages_manifest)
    manifest = json.loads(manifest_path.read_text())
    pages_dir = manifest_path.parent
    _, all_scripts = enumerate_all_scripts(model_dir)

    # Test on European Latin + Cyrillic + Greek + Japanese pages.
    test_pages = [
        pages_dir / p["file"]
        for p in manifest["pages"]
        if p["category"] in ("euro_latn", "euro_cyrl", "euro_grek", "ja")
    ]

    cases = [
        ("base_only", "NONE", []),
        ("cyrl_grek", "Cyrl,Grek", ["Cyrl", "Grek"]),
        ("jpan_only", "Jpan", ["Jpan"]),
    ]
    results = []
    md = [
        "### `SCREENAI_ENABLED_SCRIPTS` Allowlist Identity Gate (`mac-arm64`)",
        "",
        "| Case | `SCREENAI_ENABLED_SCRIPTS` | Byte-identical (All files + Allowlist vs Physical Subset) | Status |",
        "| --- | --- | ---: | --- |",
    ]
    all_ok = True
    for name, env_val, script_keys in cases:
        # 1. All files physically present, filtered via SCREENAI_ENABLED_SCRIPTS
        h_allow = run_ocr_on_images(
            Path(args.our_lib),
            model_dir,
            test_pages,
            {
                "SCREENAI_SHARED_MODEL": "1",
                "SCREENAI_SHARED_WEIGHTS_CACHE": "1",
                "SCREENAI_ENABLED_SCRIPTS": env_val,
            },
        )
        # 2. Only base + script_keys physically present in temp dir (no allowlist env var)
        with tempfile.TemporaryDirectory(prefix=f"screenai_phys_{name}_") as tmp:
            sub = Path(tmp)
            needed = set(BASE_FILES)
            for k in script_keys:
                needed.update(all_scripts[k])
            for rel in needed:
                dst = sub / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.symlink((model_dir / rel).resolve(), dst)
            h_phys = run_ocr_on_images(
                Path(args.our_lib),
                sub,
                test_pages,
                {
                    "SCREENAI_SHARED_MODEL": "1",
                    "SCREENAI_SHARED_WEIGHTS_CACHE": "1",
                    "SCREENAI_ENABLED_SCRIPTS": None,
                },
            )
        matches = sum(1 for p in test_pages if h_allow[p.name]["sha256"] == h_phys[p.name]["sha256"])
        ok = matches == len(test_pages)
        if not ok:
            all_ok = False
        results.append({"case": name, "env": env_val, "matches": matches, "total": len(test_pages), "ok": ok})
        md.append(f"| `{name}` | `{env_val}` | {matches}/{len(test_pages)} | {'PASS' if ok else 'FAIL'} |")

    Path(args.json_out).write_text(json.dumps({"ok": all_ok, "cases": results}, indent=2) + "\n")
    Path(args.md_out).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if not all_ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mh = sub.add_parser("model-hashes")
    p_mh.add_argument("--model-dir", required=True)
    p_mh.add_argument("--cipd-package", default="chromium/third_party/screen-ai/linux")
    p_mh.add_argument("--cipd-version", default="version:153.05")
    p_mh.add_argument("--cipd-instance", required=True)
    p_mh.add_argument("--out", required=True)
    p_mh.add_argument("--md-out", default="")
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
    p_mp.add_argument("--mac-hashes", default="")
    p_mp.add_argument("--linux-hashes", required=True)
    p_mp.add_argument("--out", required=True)
    p_mp.set_defaults(func=cmd_merge_pages)

    p_rb = sub.add_parser("rec-batch-exp")
    p_rb.add_argument("--mode", choices=["mac-gate", "linux-gate", "linux-bench"], required=True)
    p_rb.add_argument("--our-lib", default="")
    p_rb.add_argument("--orig-lib", default="")
    p_rb.add_argument("--spike-bench", default="")
    p_rb.add_argument("--model-dir", required=True)
    p_rb.add_argument("--testdata-dir", default="testdata")
    p_rb.add_argument("--pages-manifest", default="")
    p_rb.add_argument("--json-out", required=True)
    p_rb.add_argument("--md-out", required=True)
    p_rb.set_defaults(func=cmd_rec_batch_exp)

    p_al = sub.add_parser("allowlist-gate")
    p_al.add_argument("--our-lib", required=True)
    p_al.add_argument("--model-dir", required=True)
    p_al.add_argument("--pages-manifest", required=True)
    p_al.add_argument("--json-out", required=True)
    p_al.add_argument("--md-out", required=True)
    p_al.set_defaults(func=cmd_allowlist_gate)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
