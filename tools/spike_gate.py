#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""CI verification, profiling, and benchmarking driver for the ScreenAI OCR spike.

Subcommands:
  gate      (Deliverable A): Compare PerformOCR raw bytes of original vs ours across all testdata/.
  fallback  (Deliverable C): Verify missing script recognizer keeps first-pass text & logs once.
  filesets  (Deliverable D): Derive base + per-script file sets via SCREENAI_LOG_READS=1 and
                             cross-check against the multipass config protobuf.
  bench     (Deliverable F): Run spike_bench matrix under /usr/bin/time -v and emit JSON + Markdown.
"""
import os
import sys

# Avoid shadowing stdlib modules (e.g. tools/inspect.py vs stdlib inspect) when run without -I.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]

import argparse
import ctypes
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

CANONICAL_SUBDIRS = [
    "",
    "e2e",
    "holdout2",
    "extra_lm",
    "extra_indic",
    "extra_rot",
    "extra_curve",
    "extra_paths",
    "extra_paths_rec",
    "extra_ties",
    "extra_det",
    "extra_fuzz",
]
EXTRA_SUBDIRS = ["fuzz", "extra_lid", "probe"]

MULTIPASS_CONFIG = "gocr/gocr_models/gocr_line_recognition_omni_mobile_chrome_multiscript_2024_q4.binarypb"
MODEL_ROOT = "gocr/gocr_models/"
REC_MODEL_DIR = "gocr/gocr_models/line_recognition_mobile_convnext320_omni/"


# ---------------------------------------------------------------------------
# Minimal stdlib protobuf wire reader (used for VisualAnnotation and GOCR configs)
# ---------------------------------------------------------------------------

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


def decode_visual_annotation_lines(pb_bytes: bytes) -> list[dict]:
    lines = []
    for field, wire, val in iter_pb_fields(pb_bytes):
        if field == 2 and wire == 2:
            text = ""
            lang = ""
            for lf, lw, lv in iter_pb_fields(val):
                if lf == 3 and lw == 2:
                    text = lv.decode("utf-8", errors="replace")
                elif lf == 4 and lw == 2:
                    lang = lv.decode("utf-8", errors="replace")
            lines.append({"text": text, "language": lang})
    return lines


def parse_multipass_config(model_dir: Path) -> dict:
    """Parse multipass config map and each script's recognizer config from model_dir."""
    mp_path = model_dir / MULTIPASS_CONFIG
    raw = mp_path.read_bytes()
    inner = b""
    for f, w, v in iter_pb_fields(raw):
        if f == 2 and w == 2:
            inner = v
    config_files = {}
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

    scripts = {}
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
        file_sizes = {}
        for rel in files:
            p = model_dir / rel
            file_sizes[rel] = p.stat().st_size if p.exists() else -1
        scripts[key] = {
            "config_file": cfg_full_rel,
            "files": file_sizes,
            "total_bytes": sum(sz for sz in file_sizes.values() if sz >= 0),
        }
    return {"default_key": default_key, "scripts": scripts}


# ---------------------------------------------------------------------------
# C API worker (runs in its own subprocess so global library state is isolated)
# ---------------------------------------------------------------------------

class SkBitmap(ctypes.Structure):
    _fields_ = [
        ("ref", ctypes.c_void_p),
        ("pixels", ctypes.c_void_p),
        ("row_bytes", ctypes.c_size_t),
        ("cs", ctypes.c_void_p),
        ("color_type", ctypes.c_int32),
        ("alpha_type", ctypes.c_int32),
        ("w", ctypes.c_int32),
        ("h", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


def load_c_api(lib_path: str, model_dir: str, light_mode: bool = False):
    S = ctypes.CDLL(lib_path)
    SIZE = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_char_p)
    CONTENT = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p)

    @SIZE
    def size_cb(p):
        f = os.path.join(model_dir, p.decode("utf-8"))
        return os.path.getsize(f) if os.path.exists(f) else 0

    @CONTENT
    def content_cb(p, n, buf):
        with open(os.path.join(model_dir, p.decode("utf-8")), "rb") as fh:
            data = fh.read(n)
        ctypes.memmove(buf, data, len(data))

    S.SetFileContentFunctions.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    S.InitOCRUsingCallback.restype = ctypes.c_bool
    S.SetOCRLightMode.argtypes = [ctypes.c_bool]
    S.PerformOCR.argtypes = [ctypes.POINTER(SkBitmap), ctypes.POINTER(ctypes.c_uint32)]
    S.PerformOCR.restype = ctypes.c_void_p
    S.FreeLibraryAllocatedCharArray.argtypes = [ctypes.c_void_p]
    S.GetMaxImageDimension.restype = ctypes.c_uint32
    S.GetLibraryVersion.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]

    S.SetFileContentFunctions(size_cb, content_cb)
    if light_mode:
        S.SetOCRLightMode(True)

    t0 = time.perf_counter()
    ok = S.InitOCRUsingCallback()
    init_ms = (time.perf_counter() - t0) * 1000.0
    if not ok:
        raise RuntimeError(f"InitOCRUsingCallback failed for {lib_path}")

    major = ctypes.c_uint32(0)
    minor = ctypes.c_uint32(0)
    S.GetLibraryVersion(ctypes.byref(major), ctypes.byref(minor))

    def perform(data: bytes, w: int, h: int, ct: int):
        b = SkBitmap(
            pixels=ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p),
            row_bytes=w * (1 if ct == 14 else 4),
            color_type=ct,
            alpha_type=1,
            w=w,
            h=h,
        )
        n = ctypes.c_uint32(0)
        p = S.PerformOCR(ctypes.byref(b), ctypes.byref(n))
        out = None if not p else ctypes.string_at(p, n.value)
        if p:
            S.FreeLibraryAllocatedCharArray(p)
        return out

    # Keep callbacks alive by returning them alongside perform.
    meta = {
        "init_ms": round(init_ms, 2),
        "max_dim": int(S.GetMaxImageDimension()),
        "version": f"{major.value}.{minor.value:02d}",
    }
    return S, perform, meta, (size_cb, content_cb)


def cmd_worker(args) -> int:
    with open(args.images_json, "r", encoding="utf-8") as f:
        images = json.load(f)
    S, perform, meta, _cbs = load_c_api(args.lib, args.model_dir, light_mode=args.light)
    results = {}
    for img in images:
        im = Image.open(img).convert("RGBA")
        data = im.tobytes()
        t0 = time.perf_counter()
        out = perform(data, im.width, im.height, 4)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if out is None:
            results[img] = {"ok": False, "len": 0, "sha256": None, "text_sha256": None, "line_count": 0, "ms": round(dt_ms, 2)}
        else:
            decoded_lines = decode_visual_annotation_lines(out)
            joined_text = "\n".join(l["text"] for l in decoded_lines).encode("utf-8")
            results[img] = {
                "ok": True,
                "len": len(out),
                "sha256": hashlib.sha256(out).hexdigest(),
                "text_sha256": hashlib.sha256(joined_text).hexdigest(),
                "line_count": len(decoded_lines),
                "ms": round(dt_ms, 2),
            }
    edges = {}
    if args.edges and images:
        for name, (d, w, h, ct) in [
            ("0x0", (b"", 0, 0, 4)),
            ("unsupported_color_7", (b"\0" * 64, 4, 4, 7)),
            ("tiny_1x1", (b"\xff" * 4, 1, 1, 4)),
        ]:
            out = perform(d, w, h, ct)
            edges[name] = None if out is None else {"len": len(out), "sha256": hashlib.sha256(out).hexdigest()}
        g = Image.open(images[0]).convert("L")
        out = perform(g.tobytes(), g.width, g.height, 14)
        edges["gray8_first"] = None if out is None else {"len": len(out), "sha256": hashlib.sha256(out).hexdigest()}

    S.UninitializeOCR()
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results, "edges": edges}, f)
    return 0


# ---------------------------------------------------------------------------
# Deliverable A: Correctness gate
# ---------------------------------------------------------------------------

def collect_testdata_images(testdata_dir: Path) -> tuple[list[Path], list[Path]]:
    canonical = []
    for sub in CANONICAL_SUBDIRS:
        d = testdata_dir / sub if sub else testdata_dir
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in (".png", ".jpg"):
                canonical.append(p)
    extra = []
    for sub in EXTRA_SUBDIRS:
        d = testdata_dir / sub
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in (".png", ".jpg"):
                extra.append(p)
    return canonical, extra


def run_worker(lib: str, model_dir: str, images: list[str], edges: bool = True, light: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="spike_gate_") as td:
        in_json = os.path.join(td, "images.json")
        out_json = os.path.join(td, "out.json")
        with open(in_json, "w", encoding="utf-8") as f:
            json.dump(images, f)
        cmd = [
            sys.executable,
            "-I",
            __file__,
            "_worker",
            "--lib",
            lib,
            "--model-dir",
            model_dir,
            "--images-json",
            in_json,
            "--out-json",
            out_json,
        ]
        if edges:
            cmd.append("--edges")
        if light:
            cmd.append("--light")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Worker failed for {lib} (rc={proc.returncode}):\n{proc.stderr[-3000:]}")
        with open(out_json, "r", encoding="utf-8") as f:
            return json.load(f)


def cmd_gate(args) -> int:
    testdata_dir = Path(args.testdata_dir)
    canonical, extra = collect_testdata_images(testdata_dir)
    all_imgs = [str(p) for p in canonical + extra]
    canonical_set = {str(p) for p in canonical}

    print(f"Running Gate A on {len(canonical)} canonical + {len(extra)} extra = {len(all_imgs)} testdata images...")
    has_orig = bool(args.orig_lib and args.orig_lib != "NONE")
    orig = run_worker(args.orig_lib, args.model_dir, all_imgs, edges=True) if has_orig else None
    ours = run_worker(args.our_lib, args.model_dir, all_imgs, edges=True)

    canonical_match = 0
    canonical_text_match = 0
    canonical_mismatches = []
    extra_match = 0
    extra_text_match = 0
    extra_mismatches = []

    for img in all_imgs:
        ru = ours["results"][img]
        ro = orig["results"][img] if orig else None
        same = (ro["ok"] and ru["ok"] and ro["len"] == ru["len"] and ro["sha256"] == ru["sha256"]) if ro else ru["ok"]
        same_text = (ro["ok"] and ru["ok"] and ro.get("text_sha256") == ru.get("text_sha256")) if ro else ru["ok"]
        rel = os.path.relpath(img, testdata_dir)
        if img in canonical_set:
            if same:
                canonical_match += 1
            else:
                canonical_mismatches.append({"image": rel, "text_match": same_text, "orig": ro, "ours": ru})
            if same_text:
                canonical_text_match += 1
        else:
            if same:
                extra_match += 1
            else:
                extra_mismatches.append({"image": rel, "text_match": same_text, "orig": ro, "ours": ru})
            if same_text:
                extra_text_match += 1

    # Compare against stored testdata/*.ref.pb (informational only).
    ref_checks = []
    for ref_pb in sorted(testdata_dir.glob("*.ref.pb")):
        img = str(ref_pb).replace(".ref.pb", ".png")
        if img not in ours["results"]:
            continue
        ref_bytes = ref_pb.read_bytes()
        ref_sha = hashlib.sha256(ref_bytes).hexdigest()
        ru = ours["results"][img]
        ro = orig["results"][img] if orig else None
        ref_checks.append(
            {
                "image": os.path.relpath(img, testdata_dir),
                "ref_len": len(ref_bytes),
                "ours_matches_ref": ru["ok"] and ru["len"] == len(ref_bytes) and ru["sha256"] == ref_sha,
                "orig_matches_ref": (ro["ok"] and ro["len"] == len(ref_bytes) and ro["sha256"] == ref_sha) if ro else None,
            }
        )

    edge_matches = {k: (orig["edges"].get(k) == ours["edges"].get(k)) for k in orig["edges"]} if orig else {k: (v is not None) for k, v in ours["edges"].items()}
    report = {
        "has_orig": has_orig,
        "orig_meta": orig["meta"] if orig else None,
        "ours_meta": ours["meta"],
        "canonical_total": len(canonical),
        "canonical_match": canonical_match,
        "canonical_text_match": canonical_text_match,
        "canonical_mismatches": canonical_mismatches,
        "extra_total": len(extra),
        "extra_match": extra_match,
        "extra_text_match": extra_text_match,
        "extra_mismatches": extra_mismatches,
        "edge_checks": edge_matches,
        "ref_pb_total": len(ref_checks),
        "ref_pb_ours_match": sum(1 for r in ref_checks if r["ours_matches_ref"]),
        "ref_pb_orig_match": sum(1 for r in ref_checks if r["orig_matches_ref"]) if has_orig else None,
        "ref_pb_details": ref_checks,
        "passed": (canonical_match == len(canonical)) and all(edge_matches.values()),
    }

    if has_orig:
        lines = [
            "## Deliverable A — Correctness Gate",
            "",
            f"- **Original lib:** version `{orig['meta']['version']}`, max_dim `{orig['meta']['max_dim']}`, init `{orig['meta']['init_ms']} ms`",
            f"- **Our lib:** version `{ours['meta']['version']}`, max_dim `{ours['meta']['max_dim']}`, init `{ours['meta']['init_ms']} ms`",
            f"- **Canonical `testdata/` byte-identical:** **{canonical_match}/{len(canonical)}** (decoded line text identical: **{canonical_text_match}/{len(canonical)}**)",
            f"- **Extra `testdata/` (`fuzz`, `extra_lid`, `probe`) byte-identical:** **{extra_match}/{len(extra)}** (decoded line text identical: **{extra_text_match}/{len(extra)}**)",
            f"- **C API edge cases (`0x0`, invalid color, `1x1`, `Gray8`):** `{edge_matches}`",
            f"- **Stored `testdata/*.ref.pb` match (info only):** ours `{report['ref_pb_ours_match']}/{report['ref_pb_total']}`, "
            f"orig `{report['ref_pb_orig_match']}/{report['ref_pb_total']}`",
        ]
    else:
        lines = [
            "## Deliverable A (arm64 self-check vs stored `testdata/*.ref.pb`; no `linux-arm64` original on CIPD)",
            "",
            f"- **Our arm64 lib:** version `{ours['meta']['version']}`, max_dim `{ours['meta']['max_dim']}`, init `{ours['meta']['init_ms']} ms`",
            f"- **Canonical `testdata/` succeeded:** **{canonical_match}/{len(canonical)}**",
            f"- **Extra `testdata/` succeeded:** **{extra_match}/{len(extra)}**",
            f"- **C API edge cases (`0x0`, invalid color, `1x1`, `Gray8`):** `{edge_matches}`",
            f"- **Stored `testdata/*.ref.pb` byte-identical match (arm64 vs stored refs):** **{report['ref_pb_ours_match']}/{report['ref_pb_total']}**",
        ]
    if canonical_mismatches:
        lines.append("")
        lines.append("### Canonical Mismatches")
        for m in canonical_mismatches[:20]:
            lines.append(
                f"- `{m['image']}`: orig len={m['orig']['len']} sha={str(m['orig']['sha256'])[:12]} vs "
                f"ours len={m['ours']['len']} sha={str(m['ours']['sha256'])[:12]}"
            )
    if extra_mismatches:
        lines.append("")
        lines.append("### Extra Mismatches")
        for m in extra_mismatches[:20]:
            lines.append(
                f"- `{m['image']}`: orig len={m['orig']['len']} sha={str(m['orig']['sha256'])[:12]} vs "
                f"ours len={m['ours']['len']} sha={str(m['ours']['sha256'])[:12]}"
            )
    md = "\n".join(lines) + "\n"
    print(md)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")

    if args.require_byte_identical and not report["passed"]:
        print("FAIL: Gate A byte-identical requirement failed", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# Deliverable C: Missing-recognizer fallback test
# ---------------------------------------------------------------------------

def make_model_dir_without_prefix(src_model_dir: Path, dst_dir: Path, skip_prefix: str) -> list[str]:
    """Mirror model_dir with symlinks, omitting files in line_recognition_mobile_convnext320_omni starting with skip_prefix."""
    omitted = []
    rec_rel = Path(REC_MODEL_DIR)
    for root, dirs, files in os.walk(src_model_dir):
        rel_root = Path(root).relative_to(src_model_dir)
        out_root = dst_dir / rel_root
        out_root.mkdir(parents=True, exist_ok=True)
        for fn in files:
            src_f = Path(root) / fn
            if rel_root == rec_rel and fn.lower().startswith(skip_prefix.lower()):
                omitted.append(str(rel_root / fn))
                continue
            os.symlink(src_f.resolve(), out_root / fn)
    return sorted(omitted)


def cmd_fallback_worker(args) -> int:
    S, perform, _meta, _cbs = load_c_api(args.lib, args.model_dir, light_mode=args.light)
    im = Image.open(args.image).convert("RGBA")
    data = im.tobytes()
    outs = []
    for _ in range(args.calls):
        raw = perform(data, im.width, im.height, 4)
        if raw is None:
            outs.append({"ok": False, "lines": []})
        else:
            outs.append(
                {
                    "ok": True,
                    "len": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "lines": decode_visual_annotation_lines(raw),
                }
            )
    S.UninitializeOCR()
    Path(args.out_json).write_text(json.dumps({"calls": outs}, ensure_ascii=False), encoding="utf-8")
    return 0


def cmd_fallback(args) -> int:
    model_dir = Path(args.model_dir)
    with tempfile.TemporaryDirectory(prefix="spike_fallback_") as td:
        stripped = Path(td) / "models_no_kore"
        omitted = make_model_dir_without_prefix(model_dir, stripped, args.omit_prefix)
        if not omitted:
            raise RuntimeError(f"No files omitted for prefix {args.omit_prefix!r} under {REC_MODEL_DIR}")

        # 1. Run with full model dir in light mode -> expected first-pass result.
        light_json = Path(td) / "light.json"
        p_light = subprocess.run(
            [
                sys.executable,
                "-I",
                __file__,
                "_fallback_worker",
                "--lib",
                args.our_lib,
                "--model-dir",
                str(model_dir),
                "--image",
                args.image,
                "--calls",
                "1",
                "--light",
                "--out-json",
                str(light_json),
            ],
            capture_output=True,
            text=True,
        )
        if p_light.returncode != 0:
            raise RuntimeError(f"Light-mode reference worker failed:\n{p_light.stderr}")
        light_res = json.loads(light_json.read_text(encoding="utf-8"))["calls"][0]

        # 2. Run with full model dir in normal mode (confirm Korean recognizer normally runs and changes text or succeeds).
        full_json = Path(td) / "full.json"
        p_full = subprocess.run(
            [
                sys.executable,
                "-I",
                __file__,
                "_fallback_worker",
                "--lib",
                args.our_lib,
                "--model-dir",
                str(model_dir),
                "--image",
                args.image,
                "--calls",
                "1",
                "--out-json",
                str(full_json),
            ],
            capture_output=True,
            text=True,
        )
        if p_full.returncode != 0:
            raise RuntimeError(f"Full-mode reference worker failed:\n{p_full.stderr}")
        full_res = json.loads(full_json.read_text(encoding="utf-8"))["calls"][0]

        # 3. Run TWICE in normal mode with missing Korean recognizer.
        fb_json = Path(td) / "fallback.json"
        p_fb = subprocess.run(
            [
                sys.executable,
                "-I",
                __file__,
                "_fallback_worker",
                "--lib",
                args.our_lib,
                "--model-dir",
                str(stripped),
                "--image",
                args.image,
                "--calls",
                "2",
                "--out-json",
                str(fb_json),
            ],
            capture_output=True,
            text=True,
        )
        if p_fb.returncode != 0:
            raise RuntimeError(f"Fallback worker failed:\n{p_fb.stderr}")
        fb_calls = json.loads(fb_json.read_text(encoding="utf-8"))["calls"]

    stderr_lines = [ln for ln in p_fb.stderr.splitlines() if ln.strip()]
    fallback_log_count = sum(1 for ln in stderr_lines if "unavailable, keeping first-pass result" in ln)

    light_texts = [l["text"] for l in light_res["lines"]]
    full_texts = [l["text"] for l in full_res["lines"]]
    fb_texts_0 = [l["text"] for l in fb_calls[0]["lines"]]
    fb_texts_1 = [l["text"] for l in fb_calls[1]["lines"]]

    ok_calls = all(c["ok"] and c["len"] > 0 for c in fb_calls)
    non_empty_text = any(t.strip() for t in fb_texts_0)
    matches_first_pass = (fb_texts_0 == light_texts) and (fb_texts_1 == light_texts)
    logged_once = fallback_log_count == 1
    passed = ok_calls and non_empty_text and matches_first_pass and logged_once

    report = {
        "omitted_files": omitted,
        "calls_succeeded": ok_calls,
        "non_empty_text": non_empty_text,
        "matches_first_pass_text": matches_first_pass,
        "fallback_log_count": fallback_log_count,
        "stderr_lines": stderr_lines,
        "light_line_count": len(light_texts),
        "full_line_count": len(full_texts),
        "fallback_line_count": len(fb_texts_0),
        "first_pass_bytes_match_light": fb_calls[0].get("sha256") == light_res.get("sha256"),
        "passed": passed,
    }

    md = "\n".join(
        [
            "## Deliverable C — Missing-Recognizer Fallback Test",
            "",
            f"- **Omitted files (`{args.omit_prefix}*`):** `{len(omitted)}` files ({', '.join(Path(x).name for x in omitted)})",
            f"- **`PerformOCR` succeeded (2 consecutive calls):** `{ok_calls}`",
            f"- **Non-empty text returned:** `{non_empty_text}` ({len(fb_texts_0)} lines)",
            f"- **Matches first-pass (`light mode`) text:** `{matches_first_pass}` (raw protobuf byte-identical to light mode: `{report['first_pass_bytes_match_light']}`)",
            f"- **Fallback stderr warning count across 2 calls:** `{fallback_log_count}` (expected `1`)",
            f"- **Result:** **{'PASS' if passed else 'FAIL'}**",
        ]
    ) + "\n"
    print(md)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    if not passed:
        print("FAIL: Missing-recognizer fallback test failed", file=sys.stderr)
        print("Stderr was:\n" + p_fb.stderr, file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# Deliverable D: Real per-script file sets
# ---------------------------------------------------------------------------

def run_script_reads(run_ocr_bin: str, model_dir: str, image_path: str) -> tuple[dict[str, int], list[dict]]:
    env = os.environ.copy()
    env["SCREENAI_LOG_READS"] = "1"
    with tempfile.TemporaryDirectory(prefix="spike_reads_") as td:
        out_pb = os.path.join(td, "out.pb")
        proc = subprocess.run([run_ocr_bin, model_dir, image_path, out_pb], env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"run_ocr failed on {image_path}:\n{proc.stderr}")
        reads = {}
        for line in proc.stderr.splitlines():
            if line.startswith("SCREENAI_READ\t"):
                parts = line.split("\t")
                if len(parts) == 4 and parts[3] == "1":
                    reads[parts[1]] = int(parts[2])
        lines = decode_visual_annotation_lines(Path(out_pb).read_bytes())
    return reads, lines


def fmt_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.2f} MiB"


def cmd_filesets(args) -> int:
    model_dir = Path(args.model_dir)
    manifest = json.loads(Path(args.pages_manifest).read_text(encoding="utf-8"))
    script_images: dict[str, str] = manifest["scripts"]

    observed = {}
    observed_langs = {}
    for script, img_path in script_images.items():
        reads, lines = run_script_reads(args.run_ocr, str(model_dir), img_path)
        observed[script] = reads
        observed_langs[script] = sorted({l["language"] for l in lines if l["language"]})

    # Base set = files always read across all tested scripts (specifically Latn reads base only).
    all_sets = [set(r.keys()) for r in observed.values()]
    base_paths = sorted(set.intersection(*all_sets))
    base_files = {p: observed["Latn"][p] for p in base_paths}
    base_bytes = sum(base_files.values())

    per_script_observed = {}
    for script, reads in observed.items():
        delta = {p: sz for p, sz in sorted(reads.items()) if p not in base_files}
        per_script_observed[script] = {
            "files": delta,
            "file_count": len(delta),
            "total_bytes": sum(delta.values()),
            "detected_languages": observed_langs[script],
        }

    # Static cross-check against multipass config protobuf.
    static_mp = parse_multipass_config(model_dir)
    cross_check = {}
    for script, obs in per_script_observed.items():
        if script == "Latn":
            cross_check[script] = {
                "expected_delta_files": [],
                "observed_delta_files": sorted(obs["files"].keys()),
                "match": len(obs["files"]) == 0,
            }
            continue
        static_entry = static_mp["scripts"].get(script, {})
        expected = sorted(static_entry.get("files", {}).keys())
        got = sorted(obs["files"].keys())
        cross_check[script] = {
            "expected_delta_files": expected,
            "observed_delta_files": got,
            "match": expected == got,
        }

    # Find files shared across multiple script keys in static multipass config.
    file_to_scripts: dict[str, list[str]] = {}
    for key, info in static_mp["scripts"].items():
        if key == static_mp["default_key"]:
            continue
        for rel in info["files"]:
            file_to_scripts.setdefault(rel, []).append(key)
    shared_files = {rel: sorted(keys) for rel, keys in sorted(file_to_scripts.items()) if len(keys) > 1}

    report = {
        "base_set": {
            "files": base_files,
            "file_count": len(base_files),
            "total_bytes": base_bytes,
        },
        "observed_scripts": per_script_observed,
        "cross_check": cross_check,
        "static_multipass": static_mp,
        "shared_script_files": shared_files,
        "all_cross_checks_passed": all(v["match"] for v in cross_check.values()),
    }

    lines = [
        "## Deliverable D — Real Per-Script File Sets",
        "",
        f"### Base Set (always read: {len(base_files)} files, **{fmt_mb(base_bytes)}** / {base_bytes:,} bytes)",
        "",
        "| Relative Path | Size (bytes) | Size (MiB) |",
        "|---|---:|---:|",
    ]
    for p, sz in base_files.items():
        lines.append(f"| `{p}` | {sz:,} | {fmt_mb(sz)} |")

    lines.extend(
        [
            "",
            "### Observed Per-Script Delta Sets (runtime `SCREENAI_LOG_READS=1` vs multipass config)",
            "",
            "| Script | Delta Files | Delta Size | Total (Base + Script) | Detected Langs | Config Cross-Check |",
            "|---|---:|---:|---:|---|---|",
        ]
    )
    for script in script_images:
        obs = per_script_observed[script]
        chk = cross_check[script]["match"]
        langs = ", ".join(obs["detected_languages"]) or "—"
        lines.append(
            f"| `{script}` | {obs['file_count']} | {fmt_mb(obs['total_bytes'])} ({obs['total_bytes']:,} B) | "
            f"{fmt_mb(base_bytes + obs['total_bytes'])} | `{langs}` | {'MATCH' if chk else 'MISMATCH'} |"
        )

    lines.extend(
        [
            "",
            "### Full Multipass Config Inventory (all script keys in `gocr_line_recognition_omni_mobile_chrome_multiscript_2024_q4.binarypb`)",
            "",
            "| Key | Files | Total Size | File List |",
            "|---|---:|---:|---|",
        ]
    )
    for key, info in sorted(static_mp["scripts"].items()):
        fnames = ", ".join(f"`{Path(f).name}` ({sz:,} B)" for f, sz in info["files"].items())
        lines.append(f"| `{key}` | {len(info['files'])} | {fmt_mb(info['total_bytes'])} | {fnames} |")

    if shared_files:
        lines.extend(["", "### Shared Files Across Multiple Scripts", ""])
        for rel, keys in shared_files.items():
            sz = (model_dir / rel).stat().st_size if (model_dir / rel).exists() else 0
            lines.append(f"- `{rel}` ({fmt_mb(sz)}): shared by `{', '.join(keys)}`")

    md = "\n".join(lines) + "\n"
    print(md)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Deliverable F: Benchmarks
# ---------------------------------------------------------------------------

def parse_max_rss_kb(time_stderr: str) -> int:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", time_stderr)
    if not m:
        raise ValueError(f"Could not parse Maximum resident set size from /usr/bin/time -v output:\n{time_stderr}")
    return int(m.group(1))


def cmd_bench(args) -> int:
    manifest = json.loads(Path(args.pages_manifest).read_text(encoding="utf-8"))
    rows = []

    configs = [
        ("default", {}),
        ("2t_2p", {"SCREENAI_NUM_THREADS": "2", "SCREENAI_POOL_SIZE": "2"}),
    ]

    for script_key, script_label in [("ja", "Japanese"), ("latn", "Latin")]:
        for cap in (1600, 2048):
            images = manifest["bench"][f"{script_key}_{cap}"]
            for cfg_name, extra_env in configs:
                for light in (False, True):
                    env = os.environ.copy()
                    env.pop("SCREENAI_NUM_THREADS", None)
                    env.pop("SCREENAI_POOL_SIZE", None)
                    env.update(extra_env)
                    cmd = [
                        "/usr/bin/time",
                        "-v",
                        args.spike_bench,
                        args.model_dir,
                        "1" if light else "0",
                        str(args.runs),
                    ] + images
                    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                    if proc.returncode != 0:
                        raise RuntimeError(f"spike_bench failed ({script_key}, {cap}, {cfg_name}, light={light}):\n{proc.stderr}")
                    data = json.loads(proc.stdout.strip().splitlines()[-1])
                    rss_kb = parse_max_rss_kb(proc.stderr)
                    rss_mb = rss_kb / 1024.0
                    rows.append(
                        {
                            "arch": args.arch_label,
                            "script": script_label,
                            "cap_px": cap,
                            "threading": cfg_name,
                            "light_mode": light,
                            "cold_init_ms": data["cold_init_ms"],
                            "first_page_ms": data["first_page_ms"],
                            "median_page_ms": data["median_page_ms"],
                            "min_page_ms": data["min_page_ms"],
                            "max_page_ms": data["max_page_ms"],
                            "runs": data["runs"],
                            "peak_rss_kb": rss_kb,
                            "peak_rss_mb": round(rss_mb, 2),
                            "under_150mb": rss_mb < 150.0,
                            "under_2s": data["median_page_ms"] < 2000.0,
                        }
                    )

    header_note = (
        "Linux arm64 proxy; Android will differ (allocator, thermal throttling)"
        if "arm" in args.arch_label.lower() or "aarch64" in args.arch_label.lower()
        else f"Linux {args.arch_label} reference"
    )
    md_lines = [
        f"## Deliverable F — Benchmarks ({args.arch_label})",
        "",
        f"> **Note:** {header_note}. Report-only targets (not CI gates): peak RSS < 150 MB and median per-page < 2000 ms on arm64.",
        "",
        f"| Script | Cap (px) | Config | Light | Cold Init (ms) | First Page (ms) | Median/Page (ms, N={args.runs}) | Min–Max (ms) | Peak RSS (MB) | Targets (<150MB / <2s) |",
        "|---|---:|---|---|---:|---:|---:|---|---:|---|",
    ]
    for r in rows:
        t_rss = "OK" if r["under_150mb"] else "OVER"
        t_lat = "OK" if r["under_2s"] else "OVER"
        md_lines.append(
            f"| {r['script']} | {r['cap_px']} | `{r['threading']}` | {'on' if r['light_mode'] else 'off'} | "
            f"{r['cold_init_ms']:.1f} | {r['first_page_ms']:.1f} | **{r['median_page_ms']:.1f}** | "
            f"{r['min_page_ms']:.1f}–{r['max_page_ms']:.1f} | **{r['peak_rss_mb']:.1f}** | {t_rss} / {t_lat} |"
        )
    md = "\n".join(md_lines) + "\n"
    print(md)

    report = {
        "arch": args.arch_label,
        "note": header_note,
        "runs_per_config": args.runs,
        "results": rows,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_w = sub.add_parser("_worker")
    p_w.add_argument("--lib", required=True)
    p_w.add_argument("--model-dir", required=True)
    p_w.add_argument("--images-json", required=True)
    p_w.add_argument("--out-json", required=True)
    p_w.add_argument("--edges", action="store_true")
    p_w.add_argument("--light", action="store_true")

    p_fw = sub.add_parser("_fallback_worker")
    p_fw.add_argument("--lib", required=True)
    p_fw.add_argument("--model-dir", required=True)
    p_fw.add_argument("--image", required=True)
    p_fw.add_argument("--calls", type=int, default=1)
    p_fw.add_argument("--light", action="store_true")
    p_fw.add_argument("--out-json", required=True)

    p_g = sub.add_parser("gate")
    p_g.add_argument("--orig-lib", required=True)
    p_g.add_argument("--our-lib", required=True)
    p_g.add_argument("--model-dir", required=True)
    p_g.add_argument("--testdata-dir", default="testdata")
    p_g.add_argument("--require-byte-identical", action="store_true")
    p_g.add_argument("--json-out")
    p_g.add_argument("--md-out")

    p_fb = sub.add_parser("fallback")
    p_fb.add_argument("--our-lib", required=True)
    p_fb.add_argument("--model-dir", required=True)
    p_fb.add_argument("--image", required=True)
    p_fb.add_argument("--omit-prefix", default="kore")
    p_fb.add_argument("--json-out")
    p_fb.add_argument("--md-out")

    p_fs = sub.add_parser("filesets")
    p_fs.add_argument("--run-ocr", required=True)
    p_fs.add_argument("--model-dir", required=True)
    p_fs.add_argument("--pages-manifest", required=True)
    p_fs.add_argument("--json-out")
    p_fs.add_argument("--md-out")

    p_b = sub.add_parser("bench")
    p_b.add_argument("--spike-bench", required=True)
    p_b.add_argument("--model-dir", required=True)
    p_b.add_argument("--pages-manifest", required=True)
    p_b.add_argument("--arch-label", required=True)
    p_b.add_argument("--runs", type=int, default=12)
    p_b.add_argument("--json-out")
    p_b.add_argument("--md-out")

    args = ap.parse_args()
    handlers = {
        "_worker": cmd_worker,
        "_fallback_worker": cmd_fallback_worker,
        "gate": cmd_gate,
        "fallback": cmd_fallback,
        "filesets": cmd_filesets,
        "bench": cmd_bench,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
