#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Probe CIPD Screen AI packages using HTTP Range requests (no full archive download).

Uses CIPD's pRPC JSON API (ListPrefix + ResolveVersion + GetInstanceURL) and Python stdlib only:
  1. Lists available packages under chromium/third_party/screen-ai.
  2. Resolves package versions and signed GCS URLs for requested + discovered platforms.
  3. Verifies HTTP 206 Partial Content Range support.
  4. Parses ZIP EOCD / ZIP64 EOCD and Central Directory via Range requests.
  5. Range-fetches one compressed model entry, inflates it in memory, and verifies CRC32.
  6. Compares model files (everything except native binaries and .cipdpkg/) across platforms.

Never writes or logs proprietary file contents; outputs derived metadata only.
"""
import os
import sys

# Avoid shadowing stdlib modules (e.g. tools/inspect.py vs stdlib inspect) when run without -I.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]

import argparse
import json
import re
import struct
import urllib.error
import urllib.request
import zlib

CIPD_PRPC_BASE = "https://chrome-infra-packages.appspot.com/prpc/cipd.Repository"
PACKAGE_PREFIX = "chromium/third_party/screen-ai"
COMPRESSION_NAMES = {0: "STORED", 8: "DEFLATED"}


def prpc_call(method: str, payload: dict) -> dict:
    url = f"{CIPD_PRPC_BASE}/{method}"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "screenai-ocr-spike-probe/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    if text.startswith(")]}'"):
        text = text.split("\n", 1)[1] if "\n" in text else text[4:]
    return json.loads(text)


def list_prefix(prefix: str) -> tuple[list[str], str | None]:
    try:
        resp = prpc_call("ListPrefix", {"prefix": prefix, "recursive": True})
        pkgs = sorted(resp.get("packages", []))
        return pkgs, None
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:500]
        return [], f"ListPrefix HTTP {e.code}: {err_body}"
    except Exception as e:
        return [], f"ListPrefix error: {e}"


def range_get(url: str, start: int, end: int) -> tuple[int, bytes, dict]:
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": "screenai-ocr-spike-probe/1.0",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = resp.status
        data = resp.read()
        headers = {k.lower(): v for k, v in resp.headers.items()}
    return status, data, headers


def parse_content_range_total(header_val: str) -> int:
    m = re.match(r"bytes\s+\d+-\d+/(\d+)", header_val.strip())
    if not m:
        raise ValueError(f"Unexpected Content-Range header: {header_val!r}")
    return int(m.group(1))


def parse_central_directory(cd_bytes: bytes) -> list[dict]:
    entries = []
    pos = 0
    n = len(cd_bytes)
    while pos < n:
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            raise ValueError(f"Invalid Central Directory signature at offset {pos}: {cd_bytes[pos:pos+4]!r}")
        (
            _sig,
            _ver_made,
            _ver_need,
            _flags,
            method,
            _mod_time,
            _mod_date,
            crc32,
            comp_size,
            uncomp_size,
            fname_len,
            extra_len,
            comment_len,
            _disk_start,
            _int_attr,
            _ext_attr,
            lho,
        ) = struct.unpack_from("<4sHHHHHHIIIHHHHHII", cd_bytes, pos)
        name_start = pos + 46
        extra_start = name_start + fname_len
        comment_start = extra_start + extra_len
        name = cd_bytes[name_start:extra_start].decode("utf-8", errors="replace")
        extra = cd_bytes[extra_start:comment_start]

        if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF or lho == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                hid, hlen = struct.unpack_from("<HH", extra, ep)
                ep += 4
                chunk = extra[ep : ep + hlen]
                ep += hlen
                if hid == 0x0001:
                    zp = 0
                    if uncomp_size == 0xFFFFFFFF and zp + 8 <= len(chunk):
                        (uncomp_size,) = struct.unpack_from("<Q", chunk, zp)
                        zp += 8
                    if comp_size == 0xFFFFFFFF and zp + 8 <= len(chunk):
                        (comp_size,) = struct.unpack_from("<Q", chunk, zp)
                        zp += 8
                    if lho == 0xFFFFFFFF and zp + 8 <= len(chunk):
                        (lho,) = struct.unpack_from("<Q", chunk, zp)
                        zp += 8
                    break

        entries.append(
            {
                "path": name,
                "method": method,
                "method_name": COMPRESSION_NAMES.get(method, f"METHOD_{method}"),
                "crc32": f"{crc32:08x}",
                "crc32_int": crc32,
                "compressed_size": comp_size,
                "uncompressed_size": uncomp_size,
                "local_header_offset": lho,
                "is_dir": name.endswith("/"),
            }
        )
        pos = comment_start + comment_len
    return entries


def probe_package(package: str, label: str, version: str) -> dict:
    result = {
        "platform": label,
        "package": package,
        "requested_version": version,
        "exists": False,
    }
    try:
        resolved = prpc_call("ResolveVersion", {"package": package, "version": version})
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace").strip()[:500]
        result["error"] = f"ResolveVersion HTTP {e.code}: {err_body}"
        return result

    instance = resolved.get("instance", {})
    result["exists"] = True
    result["instance"] = instance

    url_resp = prpc_call("GetInstanceURL", {"package": package, "instance": instance})
    signed_url = url_resp.get("signedUrl") or url_resp.get("signed_url")
    if not signed_url:
        result["error"] = f"GetInstanceURL returned no signedUrl (keys: {sorted(url_resp.keys())})"
        return result

    # 1. Confirm HTTP 206 Partial Content and discover archive total size.
    status, first_byte, headers = range_get(signed_url, 0, 0)
    result["range_probe_status"] = status
    if status != 206:
        result["error"] = f"Expected HTTP 206 for Range probe, got {status}"
        return result
    if len(first_byte) != 1:
        result["error"] = f"Expected 1 byte for bytes=0-0, got {len(first_byte)}"
        return result
    total_size = parse_content_range_total(headers.get("content-range", ""))
    result["archive_size"] = total_size

    # 2. Fetch ZIP tail (up to 65557 bytes = 22-byte EOCD + 65535-byte max comment).
    tail_len = min(total_size, 65557)
    tail_start = total_size - tail_len
    st_tail, tail, _ = range_get(signed_url, tail_start, total_size - 1)
    if st_tail != 206:
        result["error"] = f"Tail Range request returned {st_tail}"
        return result

    eocd_pos = -1
    search_end = len(tail)
    while True:
        idx = tail.rfind(b"PK\x05\x06", 0, search_end)
        if idx < 0:
            break
        if idx + 22 <= len(tail):
            comment_len = struct.unpack_from("<H", tail, idx + 20)[0]
            if idx + 22 + comment_len == len(tail):
                eocd_pos = idx
                break
        search_end = idx
    if eocd_pos < 0:
        result["error"] = "ZIP EOCD signature not found in archive tail"
        return result

    _, _, _, _, total_entries, cd_size, cd_offset, _ = struct.unpack_from("<4sHHHHIIH", tail, eocd_pos)
    zip64 = False
    if eocd_pos >= 20 and tail[eocd_pos - 20 : eocd_pos - 16] == b"PK\x06\x07":
        zip64 = True
        _, _, z64_offset, _ = struct.unpack_from("<4sIQI", tail, eocd_pos - 20)
        if z64_offset >= tail_start and z64_offset + 56 <= total_size:
            z64_rec = tail[z64_offset - tail_start : z64_offset - tail_start + 56]
        else:
            st_z64, z64_rec, _ = range_get(signed_url, z64_offset, z64_offset + 55)
            if st_z64 != 206:
                result["error"] = f"ZIP64 EOCD Range request returned {st_z64}"
                return result
        if z64_rec[:4] != b"PK\x06\x06":
            result["error"] = f"Invalid ZIP64 EOCD signature: {z64_rec[:4]!r}"
            return result
        _, _, _, _, _, _, _, total_entries, cd_size, cd_offset = struct.unpack_from("<4sQHHIIQQQQ", z64_rec, 0)

    result["zip64"] = zip64
    result["cd_offset"] = cd_offset
    result["cd_size"] = cd_size
    result["eocd_entries"] = total_entries

    # 3. Fetch Central Directory by Range.
    st_cd, cd_bytes, _ = range_get(signed_url, cd_offset, cd_offset + cd_size - 1)
    if st_cd != 206 or len(cd_bytes) != cd_size:
        result["error"] = f"Central directory Range failed: status={st_cd}, got {len(cd_bytes)}/{cd_size}"
        return result

    entries = parse_central_directory(cd_bytes)
    result["entry_count"] = len(entries)
    result["total_compressed_bytes"] = sum(e["compressed_size"] for e in entries)
    result["total_uncompressed_bytes"] = sum(e["uncompressed_size"] for e in entries)

    # 4. Range-fetch one non-empty model/config entry (prefer DEFLATED), inflate, verify CRC32.
    candidates = [
        e
        for e in entries
        if not e["is_dir"]
        and not e["path"].startswith(".cipdpkg/")
        and not e["path"].endswith((".so", ".dll", ".dylib"))
        and e["compressed_size"] > 0
        and e["uncompressed_size"] > 0
    ]
    deflated_candidates = [e for e in candidates if e["method"] == 8]
    chosen = min(deflated_candidates or candidates, key=lambda e: e["compressed_size"])

    lho = chosen["local_header_offset"]
    st_lfh, lfh, _ = range_get(signed_url, lho, lho + 29)
    if st_lfh != 206 or len(lfh) != 30 or lfh[:4] != b"PK\x03\x04":
        result["error"] = f"Local file header Range failed for {chosen['path']}"
        return result
    _, _, _, _, _, _, _, _, _, lfh_fname_len, lfh_extra_len = struct.unpack_from("<4sHHHHHIIIHH", lfh, 0)
    data_start = lho + 30 + lfh_fname_len + lfh_extra_len
    data_end = data_start + chosen["compressed_size"] - 1
    st_dat, comp_data, _ = range_get(signed_url, data_start, data_end)
    if st_dat != 206 or len(comp_data) != chosen["compressed_size"]:
        result["error"] = f"Entry data Range failed for {chosen['path']}: status={st_dat}"
        return result

    if chosen["method"] == 8:
        raw = zlib.decompress(comp_data, -zlib.MAX_WBITS)
    elif chosen["method"] == 0:
        raw = comp_data
    else:
        result["error"] = f"Unsupported compression method {chosen['method']} for {chosen['path']}"
        return result

    actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
    actual_len = len(raw)
    del raw  # Never keep or log proprietary payload contents.

    result["single_entry_check"] = {
        "path": chosen["path"],
        "method": chosen["method_name"],
        "byte_range": f"{data_start}-{data_end}",
        "compressed_size": chosen["compressed_size"],
        "expected_uncompressed_size": chosen["uncompressed_size"],
        "actual_uncompressed_size": actual_len,
        "expected_crc32": chosen["crc32"],
        "actual_crc32": f"{actual_crc:08x}",
        "crc_match": actual_crc == chosen["crc32_int"] and actual_len == chosen["uncompressed_size"],
    }

    result["entries"] = [{k: v for k, v in e.items() if k != "crc32_int"} for e in entries]
    return result


def classify_entry(path: str) -> str:
    if path.startswith(".cipdpkg/"):
        return "cipd_meta"
    if path.endswith((".so", ".dll", ".dylib")):
        return "binary"
    return "model"


def compare_platforms(a: dict, b: dict) -> dict:
    if not (a.get("exists") and b.get("exists") and "entries" in a and "entries" in b):
        return {
            "comparable": False,
            "platform_a": a.get("platform"),
            "platform_b": b.get("platform"),
            "reason": "One or both platforms unavailable or failed probing",
        }

    def model_map(res: dict) -> dict:
        return {
            e["path"]: (e["crc32"], e["uncompressed_size"], e["compressed_size"])
            for e in res["entries"]
            if not e["is_dir"] and classify_entry(e["path"]) == "model"
        }

    ma, mb = model_map(a), model_map(b)
    only_a = sorted(set(ma) - set(mb))
    only_b = sorted(set(mb) - set(ma))
    common = sorted(set(ma) & set(mb))
    mismatched = []
    for p in common:
        if ma[p][0] != mb[p][0] or ma[p][1] != mb[p][1]:
            mismatched.append(
                {
                    "path": p,
                    a["platform"]: {"crc32": ma[p][0], "uncompressed_size": ma[p][1]},
                    b["platform"]: {"crc32": mb[p][0], "uncompressed_size": mb[p][1]},
                }
            )
    ocr_mismatched = [
        m for m in mismatched if m["path"].startswith(("resources/gocr/", "resources/aksara/"))
    ]
    ocr_total = sum(1 for p in ma if p.startswith(("resources/gocr/", "resources/aksara/")))
    identical = len(common) - len(mismatched)
    return {
        "comparable": True,
        "platform_a": a["platform"],
        "platform_b": b["platform"],
        "model_files_a": len(ma),
        "model_files_b": len(mb),
        "identical_count": identical,
        "only_in_a": only_a,
        "only_in_b": only_b,
        "mismatched": mismatched,
        "all_models_byte_identical": (not only_a and not only_b and not mismatched and identical > 0),
        "ocr_files_total": ocr_total,
        "ocr_files_mismatched": len(ocr_mismatched),
        "ocr_models_byte_identical": (len(ocr_mismatched) == 0 and ocr_total > 0 and not only_a and not only_b),
    }


def render_markdown(report: dict) -> str:
    lines = ["## Deliverable E — CIPD Per-File Range Download Feasibility", ""]
    disc = report.get("discovered_packages", [])
    if disc:
        lines.append(f"**Discovered CIPD packages under `{PACKAGE_PREFIX}`:** " + ", ".join(f"`{p}`" for p in disc))
    else:
        lines.append(f"**Discovered CIPD packages under `{PACKAGE_PREFIX}`:** none ({report.get('list_prefix_error', 'empty')})")
    lines.append("")

    lines.append("| Package | Exists | Instance SHA-256 | Archive Size | HTTP 206 | ZIP64 | Entries | Range Inflate + CRC32 |")
    lines.append("|---|---|---|---:|---|---|---:|---|")
    for p in report["platforms"]:
        if not p.get("exists"):
            lines.append(f"| `{p['platform']}` | No | — | — | — | — | — | {p.get('error', 'missing')} |")
            continue
        inst = p.get("instance", {}).get("hexDigest", "?")[:16] + "…"
        size_mb = f"{p.get('archive_size', 0) / (1024 * 1024):.2f} MiB"
        chk = p.get("single_entry_check", {})
        chk_str = (
            f"PASS (`{chk['path']}`, crc `{chk['actual_crc32']}`)"
            if chk.get("crc_match")
            else f"FAIL ({p.get('error', 'crc mismatch')})"
        )
        lines.append(
            f"| `{p['platform']}` | Yes | `{inst}` | {size_mb} | `{p.get('range_probe_status')}` | "
            f"{p.get('zip64')} | {p.get('entry_count', 0)} | {chk_str} |"
        )
    lines.append("")

    parities = report.get("parities", [])
    if parities:
        lines.append("### Cross-Platform Model Parity (excluding native `.so`/`.dll`/`.dylib` and `.cipdpkg/`)")
        lines.append("")
        lines.append("| Pair | All Non-Binary Files | OCR Model/Config Files (`gocr/` + `aksara/`) | Mismatched Paths |")
        lines.append("|---|---|---|---|")
        for c in parities:
            if not c.get("comparable"):
                lines.append(f"| `{c['platform_a']}` vs `{c['platform_b']}` | N/A | N/A | {c.get('reason')} |")
            else:
                all_v = f"**{'IDENTICAL' if c['all_models_byte_identical'] else 'DIFFERS'}** ({c['identical_count']}/{c['model_files_a']})"
                ocr_v = f"**{'BYTE-IDENTICAL' if c['ocr_models_byte_identical'] else 'DIFFERS'}** ({c['ocr_files_total'] - c['ocr_files_mismatched']}/{c['ocr_files_total']})"
                mm = ", ".join(f"`{m['path']}`" for m in c["mismatched"]) or "—"
                lines.append(f"| `{c['platform_a']}` vs `{c['platform_b']}` | {all_v} | {ocr_v} | {mm} |")
        lines.append("")

    for p in report["platforms"]:
        if p.get("exists") and "entries" in p:
            lines.append(f"<details><summary>Central Directory ({p['platform']}: {len(p['entries'])} entries)</summary>")
            lines.append("")
            lines.append("| Path | Method | Compressed | Uncompressed | CRC32 |")
            lines.append("|---|---|---:|---:|---|")
            for e in p["entries"]:
                lines.append(
                    f"| `{e['path']}` | {e['method_name']} | {e['compressed_size']:,} | "
                    f"{e['uncompressed_size']:,} | `{e['crc32']}` |"
                )
            lines.append("")
            lines.append("</details>")
            lines.append("")
            break

    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe CIPD Screen AI packages via HTTP Range requests.")
    ap.add_argument("--version", default="latest", help="CIPD ref/version to resolve (default: latest)")
    ap.add_argument("--platforms", nargs="+", default=["linux-amd64", "linux-arm64"])
    ap.add_argument("--json-out", help="Optional path to write full JSON metadata report")
    ap.add_argument("--md-out", help="Optional path to write Markdown summary report")
    args = ap.parse_args()

    discovered, list_err = list_prefix(PACKAGE_PREFIX)
    # Build ordered list of (package_path, label) to probe: requested first, then discovered, plus known fallbacks.
    seen = set()
    targets: list[tuple[str, str]] = []

    def add_target(pkg: str, label: str):
        if pkg not in seen:
            seen.add(pkg)
            targets.append((pkg, label))

    for plat in args.platforms:
        add_target(f"{PACKAGE_PREFIX}/{plat}", plat)
    for pkg in discovered:
        label = pkg[len(PACKAGE_PREFIX) + 1 :] if pkg.startswith(PACKAGE_PREFIX + "/") else pkg
        add_target(pkg, label)
    for fallback in ("linux", "mac-arm64", "mac-amd64", "windows-amd64"):
        add_target(f"{PACKAGE_PREFIX}/{fallback}", fallback)

    results = [probe_package(pkg, label, args.version) for pkg, label in targets]
    by_label = {r["platform"]: r for r in results}
    existing = [r for r in results if r.get("exists") and not r.get("error")]

    parities = []
    # Always compare the originally requested pair first if both exist; otherwise compare primary linux vs all other existing platforms.
    if len(args.platforms) >= 2 and all(by_label.get(p, {}).get("exists") for p in args.platforms[:2]):
        parities.append(compare_platforms(by_label[args.platforms[0]], by_label[args.platforms[1]]))
    elif len(existing) >= 2:
        anchor = next((r for r in existing if "linux" in r["platform"]), existing[0])
        for other in existing:
            if other["platform"] != anchor["platform"]:
                parities.append(compare_platforms(anchor, other))

    report = {
        "discovered_packages": discovered,
        "list_prefix_error": list_err,
        "platforms": results,
        "parities": parities,
    }

    md = render_markdown(report)
    print(md)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as f:
            f.write(md + "\n")

    if not existing:
        print("ERROR: no CIPD packages could be resolved under " + PACKAGE_PREFIX, file=sys.stderr)
        return 1
    for r in existing:
        if r.get("error") or not r.get("single_entry_check", {}).get("crc_match"):
            print(f"ERROR: probe failed for {r['platform']}: {r.get('error')}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
