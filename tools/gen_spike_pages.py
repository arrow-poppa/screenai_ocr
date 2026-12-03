#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Generate synthetic, copyright-free test pages for the ScreenAI OCR spike.

Uses OFL Noto fonts (Noto Sans/Serif CJK, Noto Sans, Arabic, Devanagari, Thai) via Pillow:
  - Japanese layouts at 1600 and 2048 px on the long side:
      * ja_vertical_dense_{1600,2048}.png (dense vertical right-to-left columns, Noto Serif CJK JP)
      * ja_bubbles_{1600,2048}.png        (synthetic speech-bubble-like blocks, Noto Sans CJK JP)
      * ja_mixed_furigana_{1600,2048}.png (mixed kana/kanji + furigana-sized ruby text)
  - Latin layouts at 1600 and 2048 px on the long side:
      * latn_dense_{1600,2048}.png
      * latn_bubbles_{1600,2048}.png
  - Single-script pages (1600 px) for per-script file-set profiling & fallback testing:
      * script_latn.png, script_jpan.png, script_kore.png, script_hani.png,
        script_arab.png, script_cyrl.png, script_deva.png, script_thai.png
"""
import os
import sys

# Avoid shadowing stdlib modules (e.g. tools/inspect.py vs stdlib inspect) when run without -I.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]

import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, features

FONT_SEARCH_DIRS = [
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
]


def find_font_files() -> list[Path]:
    found = []
    for root in FONT_SEARCH_DIRS:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix.lower() in (".ttf", ".otf", ".ttc"):
                found.append(p)
    return sorted(found)


def load_font(all_fonts: list[Path], candidates: list[str], size: int, family_hint: str | None = None):
    for pattern in candidates:
        pat_low = pattern.lower()
        for p in all_fonts:
            if pat_low in p.name.lower():
                if p.suffix.lower() == ".ttc" and family_hint:
                    hint_low = family_hint.lower()
                    for idx in range(8):
                        try:
                            f = ImageFont.truetype(str(p), size=size, index=idx)
                            fam = " ".join(f.getname()).lower()
                            if hint_low in fam:
                                return f
                        except OSError:
                            break
                try:
                    return ImageFont.truetype(str(p), size=size)
                except OSError:
                    continue
    raise FileNotFoundError(f"No matching font found for candidates={candidates}, hint={family_hint}")


VERT_REPLACE = {
    "「": "﹁",
    "」": "﹂",
    "『": "﹃",
    "』": "﹄",
    "（": "︵",
    "）": "︶",
    "ー": "｜",
    "、": "︑",
    "。": "︒",
}


def draw_vertical_column(draw: ImageDraw.ImageDraw, x: int, y_start: int, text: str, font, step: int, fill=(15, 15, 15)):
    y = y_start
    for ch in text:
        g = VERT_REPLACE.get(ch, ch)
        bbox = draw.textbbox((0, 0), g, font=font)
        gw = bbox[2] - bbox[0]
        draw.text((x - gw // 2, y), g, font=font, fill=fill)
        y += step
    return y


def make_ja_vertical_dense(out_path: Path, long_side: int, serif_jp):
    h = long_side
    w = int(round(long_side * 0.707))
    img = Image.new("RGB", (w, h), (250, 249, 245))
    draw = ImageDraw.Draw(img)
    scale = long_side / 1600.0
    font = ImageFont.truetype(serif_jp.path, size=int(round(34 * scale)), index=getattr(serif_jp, "index", 0))
    title_font = ImageFont.truetype(serif_jp.path, size=int(round(46 * scale)), index=getattr(serif_jp, "index", 0))

    columns = [
        "第一章　秋の図書館と古い記録",
        "十月の午後、静かな閲覧室の窓から柔らかな光が差し込んでいた。",
        "机の上には百年前の気象観測ノートと地図が丁寧に並べられている。",
        "「この地域の降水量記録は、現在の統計手法でも十分に検証できる。」",
        "研究員は鉛筆を走らせながら、日付と観測地点の番号を照合した。",
        "文字の多くは縦書きで記され、欄外には小さな注釈が添えられている。",
        "デジタル化を進める上で、縦組みと横組みが混在する頁の認識が課題だ。",
        "特に句読点や長音記号、かぎ括弧の配置は読み順の判定に影響する。",
        "夕暮れが近づくにつれ、中庭の銀杏並木が金色に染まって見えた。",
        "すべての資料を整理し終えた時、時計の針はすでに六時を回っていた。",
        "翌朝の会議に向けて、検証結果の要点を簡潔な報告書へまとめる。",
        "処理速度と消費メモリの両立が、携帯端末での実用化を左右する。",
    ]

    margin_x = int(round(80 * scale))
    margin_y = int(round(90 * scale))
    col_spacing = int(round(78 * scale))
    step = int(round(42 * scale))

    x = w - margin_x
    for idx, col in enumerate(columns):
        f = title_font if idx == 0 else font
        s = int(round(56 * scale)) if idx == 0 else step
        draw_vertical_column(draw, x, margin_y, col, f, s)
        x -= col_spacing
        if x < margin_x:
            break

    img.save(out_path)
    return "\n".join(columns)


def make_ja_bubbles(out_path: Path, long_side: int, sans_jp):
    h = long_side
    w = int(round(long_side * 0.707))
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    scale = long_side / 1600.0
    font = ImageFont.truetype(sans_jp.path, size=int(round(30 * scale)), index=getattr(sans_jp, "index", 0))
    small_font = ImageFont.truetype(sans_jp.path, size=int(round(24 * scale)), index=getattr(sans_jp, "index", 0))

    # Purely synthetic geometric panels (no art, just frames + subtle dot grid).
    panels = [
        (50, 50, 1080, 480),
        (50, 510, 540, 1020),
        (570, 510, 1080, 1020),
        (50, 1050, 1080, 1540),
    ]
    for x0, y0, x1, y1 in panels:
        px0, py0, px1, py1 = (int(v * scale) for v in (x0, y0, x1, y1))
        draw.rectangle([px0, py0, px1, py1], fill=(232, 235, 240), outline=(20, 20, 20), width=max(2, int(4 * scale)))
        dot_step = max(14, int(20 * scale))
        for dy in range(py0 + dot_step, py1 - dot_step, dot_step):
            for dx in range(px0 + dot_step, px1 - dot_step, dot_step):
                draw.point((dx, dy), fill=(195, 200, 210))

    bubbles = [
        # (cx, cy, rx, ry, list_of_vertical_cols)
        (880, 260, 155, 180, ["おはよう！", "今日は新しい", "実験を始めるよ"]),
        (270, 260, 175, 170, ["了解です。", "端末のメモリ使用量も", "一緒に測りましょう"]),
        (295, 760, 190, 210, ["縦書きの吹き出しは", "行間が狭いけれど", "正確に読めるかな？"]),
        (825, 760, 200, 210, ["文字サイズが変わっても", "大丈夫なように", "複数パターン試そう"]),
        (780, 1295, 240, 195, ["日本語モデルだけ", "個別に取得できれば", "容量を抑えられるね"]),
        (280, 1295, 195, 190, ["よし、ベンチマークの", "結果を確認しよう！"]),
    ]
    step = int(round(36 * scale))
    col_dx = int(round(42 * scale))
    for cx, cy, rx, ry, cols in bubbles:
        scx, scy, srx, sry = (int(v * scale) for v in (cx, cy, rx, ry))
        draw.ellipse(
            [scx - srx, scy - sry, scx + srx, scy + sry],
            fill=(255, 255, 255),
            outline=(15, 15, 15),
            width=max(2, int(3 * scale)),
        )
        total_w = (len(cols) - 1) * col_dx
        start_x = scx + total_w // 2
        for ci, col in enumerate(cols):
            col_h = len(col) * step
            start_y = scy - col_h // 2
            draw_vertical_column(draw, start_x - ci * col_dx, start_y, col, font, step)

    # Add a synthetic narration box (horizontal Japanese).
    nx0, ny0, nx1, ny1 = (int(v * scale) for v in (80, 1465, 510, 1520))
    draw.rectangle([nx0, ny0, nx1, ny1], fill=(255, 255, 255), outline=(15, 15, 15), width=max(2, int(2 * scale)))
    draw.text((nx0 + int(14 * scale), ny0 + int(10 * scale)), "※ 合成テスト頁（著作権フリー）", font=small_font, fill=(20, 20, 20))

    img.save(out_path)
    gt_lines = [col for _, _, _, _, cols in bubbles for col in cols]
    gt_lines.append("※ 合成テスト頁（著作権フリー）")
    return "\n".join(gt_lines)


def make_ja_mixed_furigana(out_path: Path, long_side: int, sans_jp, serif_jp):
    h = long_side
    w = int(round(long_side * 0.707))
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    scale = long_side / 1600.0
    base_font = ImageFont.truetype(serif_jp.path, size=int(round(36 * scale)), index=getattr(serif_jp, "index", 0))
    ruby_font = ImageFont.truetype(sans_jp.path, size=int(round(16 * scale)), index=getattr(sans_jp, "index", 0))
    head_font = ImageFont.truetype(sans_jp.path, size=int(round(42 * scale)), index=getattr(sans_jp, "index", 0))

    # Top half: horizontal Japanese mixed kana/kanji with furigana above kanji runs.
    draw.text((int(70 * scale), int(60 * scale)), "技術検証メモ：振り仮名付き混在レイアウト", font=head_font, fill=(10, 10, 10))
    draw.line([(int(70 * scale), int(120 * scale)), (w - int(70 * scale), int(120 * scale))], fill=(40, 40, 40), width=max(1, int(2 * scale)))

    horiz_lines = [
        [("漢字", "かんじ"), ("と", ""), ("仮名", "かな"), ("および", ""), ("カタカナ", ""), ("が", ""), ("混在", "こんざい"), ("する", ""), ("文章", "ぶんしょう"), ("です。", "")],
        [("軽量", "けいりょう"), ("モデル", ""), ("の", ""), ("推論", "すいろん"), ("速度", "そくど"), ("と", ""), ("精度", "せいど"), ("を", ""), ("評価", "ひょうか"), ("します。", "")],
        [("携帯端末", "けいたいたんまつ"), ("で", ""), ("快適", "かいてき"), ("に", ""), ("動作", "どうさ"), ("する", ""), ("条件", "じょうけん"), ("を", ""), ("探ります。", "")],
        [("縦書き", "たてがき"), ("と", ""), ("横書き", "よこがき"), ("の", ""), ("両方", "りょうほう"), ("を", ""), ("確認", "かくにん"), ("しましょう。", "")],
    ]
    y = int(170 * scale)
    for segments in horiz_lines:
        x = int(80 * scale)
        for text, ruby in segments:
            bb = draw.textbbox((0, 0), text, font=base_font)
            tw = bb[2] - bb[0]
            draw.text((x, y), text, font=base_font, fill=(15, 15, 15))
            if ruby:
                rb = draw.textbbox((0, 0), ruby, font=ruby_font)
                rw = rb[2] - rb[0]
                rx = x + (tw - rw) // 2
                draw.text((rx, y - int(22 * scale)), ruby, font=ruby_font, fill=(50, 50, 50))
            x += tw + int(2 * scale)
        y += int(95 * scale)

    # Bottom half: vertical columns with small right-side furigana.
    draw.line([(int(70 * scale), int(620 * scale)), (w - int(70 * scale), int(620 * scale))], fill=(120, 120, 120), width=max(1, int(2 * scale)))
    vert_cols = [
        [("光学", "こうがく"), ("文字", "もじ"), ("認識", "にんしき"), ("の", ""), ("検証", "けんしょう"), ("結果", "けっか"), ("を", ""), ("記録", "きろく"), ("する。", "")],
        [("日本語", "にほんご"), ("の", ""), ("書籍", "しょせき"), ("や", ""), ("漫画", "まんが"), ("では", ""), ("ルビ", ""), ("が", ""), ("多い。", "")],
        [("小さな", ""), ("仮名", "かな"), ("が", ""), ("本文", "ほんぶん"), ("の", ""), ("認識", "にんしき"), ("に", ""), ("影響", "えいきょう"), ("するか", ""), ("調べる。", "")],
        [("解像度", "かいぞうど"), ("の", ""), ("違い", "ちがい"), ("による", ""), ("処理時間", "しょりじかん"), ("も", ""), ("比較", "ひかく"), ("する。", "")],
        [("必要", "ひつよう"), ("な", ""), ("言語", "げんご"), ("パック", ""), ("だけ", ""), ("取得", "しゅとく"), ("できる", ""), ("設計", "せっけい"), ("が", ""), ("理想", "りそう"), ("だ。", "")],
    ]
    step = int(42 * scale)
    ruby_step = int(18 * scale)
    col_x = w - int(140 * scale)
    for col in vert_cols:
        cy = int(670 * scale)
        for text, ruby in col:
            start_cy = cy
            for ch in text:
                g = VERT_REPLACE.get(ch, ch)
                bb = draw.textbbox((0, 0), g, font=base_font)
                gw = bb[2] - bb[0]
                draw.text((col_x - gw // 2, cy), g, font=base_font, fill=(15, 15, 15))
                cy += step
            if ruby:
                span = cy - start_cy
                rh = len(ruby) * ruby_step
                ry = start_cy + max(0, (span - rh) // 2)
                rx = col_x + int(28 * scale)
                for rch in ruby:
                    draw.text((rx, ry), rch, font=ruby_font, fill=(55, 55, 55))
                    ry += ruby_step
        col_x -= int(165 * scale)

    img.save(out_path)
    gt_lines = ["技術検証メモ：振り仮名付き混在レイアウト"]
    gt_lines.extend("".join(t for t, _ in segs) for segs in horiz_lines)
    gt_lines.extend("".join(t for t, _ in col) for col in vert_cols)
    return "\n".join(gt_lines)


def make_latn_dense(out_path: Path, long_side: int, sans_font):
    h = long_side
    w = int(round(long_side * 0.707))
    img = Image.new("RGB", (w, h), (252, 252, 250))
    draw = ImageDraw.Draw(img)
    scale = long_side / 1600.0
    title_f = ImageFont.truetype(sans_font.path, size=int(round(40 * scale)))
    body_f = ImageFont.truetype(sans_font.path, size=int(round(26 * scale)))

    draw.text((int(70 * scale), int(65 * scale)), "Offline OCR Performance Evaluation Report", font=title_f, fill=(15, 15, 15))
    paragraphs = [
        "1. Architecture Overview",
        "Local optical character recognition removes network latency and preserves user privacy.",
        "The detection stage locates rotated and curved text lines across multi-scale image pyramids.",
        "Each detected line is cropped, deskewed, and normalized to a fixed height of thirty-two pixels.",
        "",
        "2. Multi-Pass Recognition Pipeline",
        "The first pass uses a compact multi-script model to decode Latin text and predict script IDs.",
        "Lines identified as Japanese, Korean, Chinese, Arabic, or Indic are routed to dedicated models.",
        "When a dedicated script pack is not installed locally, the engine keeps the first-pass text.",
        "",
        "3. Memory and Threading Constraints on Mobile",
        "Desktop defaults allocate four detector threads and a pool of four recognizer interpreters.",
        "On mobile devices with limited RAM and thermal budgets, tuning threads and pool size is vital.",
        "Peak resident set size should remain comfortably below 150 MB while keeping latency under 2 s.",
        "",
        "4. Per-Language Asset Packaging",
        "Downloading only the base bundle plus the user's selected script packs saves tens of megabytes.",
        "HTTP Range requests against ZIP central directories allow fetching individual model files cleanly.",
        "Every downloaded file is verified against its central directory CRC32 checksum before activation.",
        "",
        "5. Summary of Measured Metrics",
        "Cold initialization, first-page latency, steady-state median per-page time, and peak RSS",
        "are recorded across image resolution caps (1600 px vs 2048 px) and light mode settings.",
    ]
    y = int(145 * scale)
    for line in paragraphs:
        if not line:
            y += int(24 * scale)
            continue
        draw.text((int(75 * scale), y), line, font=body_f, fill=(20, 20, 20))
        y += int(52 * scale)
    img.save(out_path)
    return "\n".join(["Offline OCR Performance Evaluation Report"] + [l for l in paragraphs if l])


def make_latn_bubbles(out_path: Path, long_side: int, sans_font):
    h = long_side
    w = int(round(long_side * 0.707))
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    scale = long_side / 1600.0
    font = ImageFont.truetype(sans_font.path, size=int(round(26 * scale)))

    panels = [
        (50, 50, 1080, 500),
        (50, 530, 540, 1030),
        (570, 530, 1080, 1030),
        (50, 1060, 1080, 1540),
    ]
    for x0, y0, x1, y1 in panels:
        px0, py0, px1, py1 = (int(v * scale) for v in (x0, y0, x1, y1))
        draw.rectangle([px0, py0, px1, py1], fill=(235, 238, 242), outline=(20, 20, 20), width=max(2, int(4 * scale)))

    bubbles = [
        (300, 270, 210, 160, ["GOOD MORNING!", "ARE THE BENCHMARK", "PAGES READY YET?"]),
        (820, 270, 210, 160, ["YES, ALL SYNTHETIC", "PAGES ARE GENERATED", "WITH NOTO FONTS."]),
        (295, 780, 210, 175, ["HOW FAST IS IT", "WITH TWO THREADS", "AND POOL SIZE TWO?"]),
        (825, 780, 210, 175, ["WE WILL MEASURE", "BOTH 1600 PX AND", "2048 PX CAPS!"]),
        (560, 1300, 360, 165, ["REMEMBER TO CHECK PEAK RSS", "WITH LIGHT MODE ON AND OFF", "ON ARM64 AND X86-64 RUNNERS."]),
    ]
    lh = int(round(38 * scale))
    for cx, cy, rx, ry, lines in bubbles:
        scx, scy, srx, sry = (int(v * scale) for v in (cx, cy, rx, ry))
        draw.ellipse([scx - srx, scy - sry, scx + srx, scy + sry], fill=(255, 255, 255), outline=(15, 15, 15), width=max(2, int(3 * scale)))
        sy = scy - (len(lines) * lh) // 2
        for i, line in enumerate(lines):
            bb = draw.textbbox((0, 0), line, font=font)
            tw = bb[2] - bb[0]
            draw.text((scx - tw // 2, sy + i * lh), line, font=font, fill=(15, 15, 15))
    img.save(out_path)
    return "\n".join(line for _, _, _, _, lines in bubbles for line in lines)


def make_script_page(out_path: Path, font_obj, title_lines: list[str], rtl: bool = False):
    w, h = 1200, 1600
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_obj.path, size=44, index=getattr(font_obj, "index", 0))
    has_raqm = features.check("raqm")
    y = 120
    for line in title_lines:
        kwargs = {}
        if has_raqm:
            kwargs["direction"] = "rtl" if rtl else "ltr"
        bb = draw.textbbox((0, 0), line, font=font, **kwargs)
        tw = bb[2] - bb[0]
        x = (w - 100 - tw) if rtl else 100
        draw.text((x, y), line, font=font, fill=(15, 15, 15), **kwargs)
        y += 110
    img.save(out_path)


def make_euro_prose_page(out_path: Path, font_obj, title: str, paragraphs: list[list[str]], caption: list[str] | None = None, long_side: int = 1600) -> str:
    h = long_side
    w = int(round(long_side * 0.72))
    img = Image.new("RGB", (w, h), (252, 251, 248))
    draw = ImageDraw.Draw(img)
    title_font = ImageFont.truetype(font_obj.path, size=40, index=getattr(font_obj, "index", 0))
    body_font = ImageFont.truetype(font_obj.path, size=28, index=getattr(font_obj, "index", 0))
    cap_font = ImageFont.truetype(font_obj.path, size=20, index=getattr(font_obj, "index", 0))

    gt: list[str] = []
    x = 76
    y = 72
    draw.text((x, y), title, font=title_font, fill=(18, 18, 22))
    gt.append(title)
    y += 66
    draw.line([(x, y), (w - x, y)], fill=(170, 170, 175), width=2)
    y += 28

    for para in paragraphs:
        for line in para:
            draw.text((x, y), line, font=body_font, fill=(22, 22, 24))
            gt.append(line)
            y += 40
        y += 22

    if caption:
        y = max(y + 24, h - 180)
        draw.rectangle([x, y - 12, w - x, y + len(caption) * 30 + 16], fill=(242, 242, 240), outline=(165, 165, 170), width=2)
        cy = y + 4
        for line in caption:
            draw.text((x + 18, cy), line, font=cap_font, fill=(35, 35, 40))
            gt.append(line)
            cy += 30

    img.save(out_path, "PNG")
    return "\n".join(gt)


def make_euro_twocol_page(out_path: Path, font_obj, title: str, left_lines: list[str], right_lines: list[str], long_side: int = 1600) -> str:
    h = long_side
    w = int(round(long_side * 0.75))
    img = Image.new("RGB", (w, h), (253, 252, 250))
    draw = ImageDraw.Draw(img)
    title_font = ImageFont.truetype(font_obj.path, size=38, index=getattr(font_obj, "index", 0))
    body_font = ImageFont.truetype(font_obj.path, size=24, index=getattr(font_obj, "index", 0))

    gt: list[str] = []
    margin = 64
    y = 64
    draw.text((margin, y), title, font=title_font, fill=(15, 15, 20))
    gt.append(title)
    y += 60
    draw.line([(margin, y), (w - margin, y)], fill=(150, 150, 155), width=2)
    y += 28

    mid = w // 2
    draw.line([(mid, y), (mid, h - 80)], fill=(200, 200, 205), width=2)

    yl = y
    for line in left_lines:
        draw.text((margin, yl), line, font=body_font, fill=(20, 20, 24))
        gt.append(line)
        yl += 38

    yr = y
    for line in right_lines:
        draw.text((mid + 28, yr), line, font=body_font, fill=(20, 20, 24))
        gt.append(line)
        yr += 38

    img.save(out_path, "PNG")
    return "\n".join(gt)


def make_euro_novel_page(out_path: Path, font_obj, title: str, panels: list[tuple[tuple[int, int, int, int], list[str], bool]], long_side: int = 1600) -> str:
    h = long_side
    w = int(round(long_side * 0.72))
    img = Image.new("RGB", (w, h), (236, 236, 238))
    draw = ImageDraw.Draw(img)
    title_font = ImageFont.truetype(font_obj.path, size=32, index=getattr(font_obj, "index", 0))
    body_font = ImageFont.truetype(font_obj.path, size=26, index=getattr(font_obj, "index", 0))

    gt: list[str] = []
    draw.rectangle([40, 36, w - 40, h - 36], fill=(246, 246, 246), outline=(40, 40, 45), width=4)
    draw.text((68, 56), title, font=title_font, fill=(20, 20, 25))
    gt.append(title)

    for (x0, y0, x1, y1), lines, is_bubble in panels:
        if is_bubble:
            draw.rounded_rectangle([x0, y0, x1, y1], radius=36, fill=(255, 255, 255), outline=(30, 30, 35), width=3)
        else:
            draw.rectangle([x0, y0, x1, y1], fill=(252, 250, 242), outline=(60, 60, 65), width=3)
        ty = y0 + 28
        for line in lines:
            draw.text((x0 + 28, ty), line, font=body_font, fill=(15, 15, 18))
            gt.append(line)
            ty += 38

    img.save(out_path, "PNG")
    return "\n".join(gt)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic OCR test pages for the spike.")
    ap.add_argument("--out-dir", required=True, help="Output directory for generated PNGs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_fonts = find_font_files()
    raqm_ok = features.check("raqm")
    print(f"Found {len(all_fonts)} font files; Pillow libraqm={raqm_ok}")

    sans_jp = load_font(all_fonts, ["NotoSansCJK-Regular.ttc", "NotoSansJP-Regular", "NotoSansCJK"], 32, "jp")
    serif_jp = load_font(all_fonts, ["NotoSerifCJK-Regular.ttc", "NotoSerifJP-Regular", "NotoSerifCJK"], 32, "jp")
    sans_kr = load_font(all_fonts, ["NotoSansCJK-Regular.ttc", "NotoSansKR-Regular", "NotoSansCJK"], 44, "kr")
    sans_sc = load_font(all_fonts, ["NotoSansCJK-Regular.ttc", "NotoSansSC-Regular", "NotoSansCJK"], 44, "sc")
    sans_latn = load_font(all_fonts, ["NotoSans-Regular.ttf", "DejaVuSans.ttf"], 32)
    serif_latn = load_font(all_fonts, ["NotoSerif-Regular.ttf", "NotoSans-Regular.ttf", "DejaVuSerif.ttf"], 32)
    sans_arab = load_font(all_fonts, ["NotoSansArabic-Regular.ttf", "NotoNaskhArabic-Regular.ttf", "DejaVuSans.ttf"], 44)
    sans_deva = load_font(all_fonts, ["NotoSansDevanagari-Regular.ttf", "NotoSerifDevanagari-Regular.ttf"], 44)
    sans_thai = load_font(all_fonts, ["NotoSansThai-Regular.ttf", "NotoSerifThai-Regular.ttf"], 44)

    manifest = {"raqm": raqm_ok, "bench": {}, "euro": {}, "scripts": {}, "ground_truth": {}, "pages": []}

    def record_page(path: Path, category: str, lang: str, script: str, layout: str, gt_text: str):
        with Image.open(path) as im:
            pw, ph = im.size
        manifest["ground_truth"][str(path)] = gt_text
        manifest["pages"].append({
            "file": path.name,
            "category": category,
            "lang": lang,
            "script": script,
            "layout": layout,
            "width": pw,
            "height": ph,
            "ground_truth": gt_text,
        })

    # 1. Primary European Latin pages (EN, PT, ES, FR, DE, IT, PL+Nordic) with rich diacritics & realistic layouts.
    euro_latn_files = []

    p_en = out_dir / "euro_latn_en_prose.png"
    gt_en = make_euro_prose_page(
        p_en,
        serif_latn,
        "Field Notes on Offline Optical Character Recognition",
        [
            [
                "On a crisp autumn morning, the quiet reading room filled with",
                "soft window light. Spread across the oak desk were paperback",
                "editions, dense technical manuals, and carefully dated notes.",
            ],
            [
                "“Latency and memory both matter — especially on mid-range",
                "phones,” the engineer explained. “An offline reader shouldn't",
                "stall while flipping pages, nor hold hundreds of megabytes…”",
            ],
            [
                "Benchmarking across European languages checks punctuation,",
                "contractions, hyphenated compounds, and small footnote type",
                "so every engine is measured under realistic reading workloads.",
            ],
        ],
        caption=[
            "Fig. 1: English prose benchmark — “testing quotes, em-dashes —, ellipses …, and 20 px captions.”",
            "Source: Synthetic OFL Noto Serif test page for local Android OCR evaluation.",
        ],
    )
    record_page(p_en, "euro_latn", "en", "Latn", "prose", gt_en)
    euro_latn_files.append(str(p_en))

    p_pt = out_dir / "euro_latn_pt_prose.png"
    gt_pt = make_euro_prose_page(
        p_pt,
        serif_latn,
        "Crônica da Estação — Edição de Outono",
        [
            [
                "Na manhã de sábado, a névoa cobria o coração da cidade antiga.",
                "As estações ferroviárias guardavam histórias de viagens longínquas,",
                "cartões-postais amarelados e anotações feitas à mão com precisão.",
            ],
            [
                "«Não há solução mágica — disse o técnico —, porém a medição",
                "contínua garante ótima precisão em dispositivos móveis offline.»",
                "Atenção especial foi dada a acentuação: ç, ã, õ, é, ê, à, ó, ú…",
            ],
            [
                "Além disso, a comparação entre motores locais avalia latência,",
                "memória máxima e taxa de erro em parágrafos densos de leitura.",
                "Após a execução, os modelos podem ser descarregados com segurança.",
            ],
        ],
        caption=[
            "Nota técnica: avaliação em português brasileiro e europeu (ç, ã, õ, ê, à, —, …).",
            "Fonte livre Noto Serif; imagem gerada sinteticamente para validação de OCR local.",
        ],
    )
    record_page(p_pt, "euro_latn", "pt", "Latn", "prose", gt_pt)
    euro_latn_files.append(str(p_pt))

    p_es = out_dir / "euro_latn_es_twocol.png"
    gt_es = make_euro_twocol_page(
        p_es,
        sans_latn,
        "Crónica de Ingeniería — Dos Columnas",
        [
            "En el diseño de lectores digitales,",
            "la nitidez tipográfica resulta clave.",
            "¡Qué difícil era leer páginas con",
            "diacríticos pequeños años atrás!",
            "Palabras como «pingüino», «niño»,",
            "«canción», «árbol» y «vergüenza»",
            "ponen a prueba cada modelo óptico.",
            "¿Cómo medir el rendimiento real?",
            "Se registran milisegundos por hoja,",
            "memoria residente y tasa de error.",
            "Cada párrafo mantiene puntuación:",
            "comillas «españolas», guión — y …",
        ],
        [
            "La descarga modular permite elegir",
            "únicamente los alfabetos necesarios.",
            "El conjunto base cubre el alfabeto",
            "latino completo sin archivos extra.",
            "Así se ahorran decenas de megabytes",
            "en teléfonos con poca memoria RAM.",
            "Cuando el usuario cierra el lector,",
            "el motor libera casi toda la memoria",
            "mediante purga explícita del heap.",
            "Esta prueba en dos columnas valida",
            "el orden de lectura y la precisión",
            "sobre texto español auténtico.",
        ],
    )
    record_page(p_es, "euro_latn", "es", "Latn", "two_column", gt_es)
    euro_latn_files.append(str(p_es))

    p_fr = out_dir / "euro_latn_fr_novel.png"
    gt_fr = make_euro_novel_page(
        p_fr,
        sans_latn,
        "Chapitre IV — L'Écho du Crépuscule",
        [
            (
                (70, 120, 1080, 310),
                [
                    "À l'aube, les cloches résonnaient déjà sur la place déserte.",
                    "L'œuvre ancienne reposait près de la fenêtre, éclairée d'une",
                    "lueur pâle — comme un secret oublié depuis des décennies…",
                ],
                False,
            ),
            (
                (90, 350, 660, 580),
                [
                    "« Es-tu sûr qu'elle reviendra",
                    "avant midi ? demanda Hélène.",
                    "Le train d'Orléans n'attend",
                    "jamais les retardataires ! »",
                ],
                True,
            ),
            (
                (440, 620, 1060, 850),
                [
                    "« Ne t'inquiète pas, répondit",
                    "François d'un ton apaisé.",
                    "J'ai vérifié l'horaire : où",
                    "qu'elle soit, elle réussira. »",
                ],
                True,
            ),
            (
                (80, 900, 1070, 1140),
                [
                    "Sous les voûtes de pierre, le cœur battant, ils écoutèrent",
                    "l'annonce résonner : « Voie nº 3, départ imminent pour",
                    "Besançon, Chambéry et Genève — veuillez fermer les portes. »",
                ],
                False,
            ),
            (
                (160, 1190, 980, 1420),
                [
                    "« Cette fois-ci, c'est le bon départ !",
                    "Prends ton cahier, tes lunettes et",
                    "n'oublie surtout pas la clé d'or… »",
                ],
                True,
            ),
        ],
    )
    record_page(p_fr, "euro_latn", "fr", "Latn", "novel_bubbles", gt_fr)
    euro_latn_files.append(str(p_fr))

    p_de = out_dir / "euro_latn_de_caption.png"
    gt_de = make_euro_prose_page(
        p_de,
        serif_latn,
        "Überblick: Lokale Texterkennung auf Mobilgeräten",
        [
            [
                "Die zuverlässige Erkennung deutschsprachiger Texte verlangt",
                "große Sorgfalt bei Umlauten (ä, ö, ü, Ä, Ö, Ü) und beim Eszett (ß).",
                "Begriffe wie „Straße“, „Größe“, „Übung“ und „Maßnahme“ erscheinen",
                "in nahezu jedem Roman, Fachartikel oder Nachrichtenbericht.",
            ],
            [
                "Ein schlankes Modell reduziert nicht nur den Speicherverbrauch,",
                "sondern verkürzt auch die Ladezeit — selbst auf älteren Geräten.",
                "Durch gezielte Stapelgrößen lässt sich der Spitzenbedarf spürbar",
                "senken, ohne die Genauigkeit der Zeichenerkennung zu gefährden…",
            ],
            [
                "Besonders bei Fußnoten und Bildunterschriften mit kleiner Schrift",
                "zeigt sich, wie stabil Detektor und Erkenner zusammenarbeiten.",
            ],
        ],
        caption=[
            "Abb. 1: Kleine Bildunterschrift — „Qualitätsprüfung für ä, ö, ü, ß, Ä, Ö, Ü und Gedankenstrich —“.",
            "Hinweis: Messung der Zeichenfehlerrate (CER) bei 20 px Schriftgröße und voller Seitenauflösung.",
            "Quelle: Synthetische Testseite mit OFL-Schriftart (Noto Serif), ohne urheberrechtliches Material.",
        ],
    )
    record_page(p_de, "euro_latn", "de", "Latn", "caption", gt_de)
    euro_latn_files.append(str(p_de))

    p_it = out_dir / "euro_latn_it_prose.png"
    gt_it = make_euro_prose_page(
        p_it,
        serif_latn,
        "Appunti sulla Lettura Digitale — Città e Memorie",
        [
            [
                "Nel pomeriggio d'autunno la biblioteca era silenziosa e luminosa.",
                "Perché conservare così tante edizioni tascabili? «È una questione",
                "di memoria e qualità — rispose l'archivista —, nulla va perduto.»",
            ],
            [
                "Le vocali accentate italiane (à, è, é, ì, ò, ù) determinano spesso",
                "il significato esatto della frase: città, caffè, perché, lunedì,",
                "però, virtù, più e già devono risultare sempre nitide e corrette.",
            ],
            [
                "Un motore locale veloce consente di tradurre o annotare qualsiasi",
                "pagina senza inviare immagini in rete, tutelando così la riservatezza",
                "e garantendo risposte coerenti anche in modalità aereo…",
            ],
        ],
        caption=[
            "Nota: verifica della precisione su prosa italiana con accenti gravi e acuti (à, è, é, ì, ò, ù).",
        ],
    )
    record_page(p_it, "euro_latn", "it", "Latn", "prose", gt_it)
    euro_latn_files.append(str(p_it))

    p_pl = out_dir / "euro_latn_pl_twocol.png"
    gt_pl = make_euro_twocol_page(
        p_pl,
        sans_latn,
        "Przegląd Języków Europejskich — Znaki Diakrytyczne",
        [
            "W języku polskim znaki diakrytyczne",
            "występują niemal w każdym zdaniu:",
            "zażółć gęślą jaźń — klasyczny test",
            "obejmujący ą, ć, ę, ł, ń, ó, ś, ź, ż.",
            "Książka, źródło, żółć, szczęście,",
            "późny wieczór i ciężka praca dają",
            "świetny sprawdzian rozpoznawania.",
            "Dokładność w trybie offline zależy",
            "od jakości modelu oraz rozdzielczości.",
            "Każda linia tekstu jest weryfikowana",
            "względem wzorcowego zapisu znaków…",
        ],
        [
            "Dodatkowe znaki północne i środkowe:",
            "duńskie i norweskie ø, å, æ: København,",
            "Ålborg, fjord i północny wiatr.",
            "Węgierskie ő i ű: erdő, fű, gyönyörű,",
            "a także czeskie i niemieckie przykłady:",
            "„Prüfung“, «Réseau» i długi myślnik —",
            "wszystkie w jednym układzie kolumn.",
            "Ten arkusz testowy sprawdza stabilność",
            "rozpoznawania alfabetu łacińskiego",
            "bez potrzeby dodatkowych pakietów.",
        ],
    )
    record_page(p_pl, "euro_latn", "pl", "Latn", "two_column", gt_pl)
    euro_latn_files.append(str(p_pl))

    # 2. Secondary European scripts: Cyrillic (RU, UK) and Greek (EL).
    euro_cyrl_files = []

    p_ru = out_dir / "euro_cyrl_ru_prose.png"
    gt_ru = make_euro_prose_page(
        p_ru,
        serif_latn,
        "Очерк о локальном распознавании текста",
        [
            [
                "Осенним вечером в тихой библиотеке зажглись тёплые лампы.",
                "На деревянном столе лежали старые журналы, карты и заметки,",
                "аккуратно переписанные от руки ещё полвека назад.",
            ],
            [
                "«Автономный движок обязан работать быстро и предсказуемо —",
                "отметил инженер —, особенно на смартфонах с ограниченной памятью.»",
                "Буквы ё, й, щ, ъ, ы, ь, э, ю, я проверяют точность кириллицы…",
            ],
            [
                "После завершения работы память освобождается, а отдельные",
                "языковые пакеты загружаются только при необходимости.",
            ],
        ],
        caption=[
            "Примечание: тестовая страница на русском языке (кириллица, шрифт Noto Serif).",
        ],
    )
    record_page(p_ru, "euro_cyrl", "ru", "Cyrl", "prose", gt_ru)
    euro_cyrl_files.append(str(p_ru))

    p_uk = out_dir / "euro_cyrl_uk_twocol.png"
    gt_uk = make_euro_twocol_page(
        p_uk,
        sans_latn,
        "Український текст — Дві колонки",
        [
            "Українська абетка містить особливі",
            "літери: є, і, ї та ґ, які важливо",
            "розпізнавати без жодних помилок.",
            "Слова «Київ», «їжак», «ґанок»,",
            "«мрія», «єдність» і «сільський»",
            "перевіряють якість моделі кирилиці.",
            "Локальна обробка працює без мережі",
            "та зберігає приватність читача.",
            "Кожну сторінку оцінюємо за часом",
            "і відсотком помилок символів…",
        ],
        [
            "Модульне завантаження дозволяє",
            "тримати на пристрої лише потрібні",
            "мовні пакети та економити місце.",
            "Навіть якщо завантажено всі мови,",
            "список дозволених скриптів не дає",
            "зайвим моделям займати пам'ять.",
            "Цей двоколонковий макет перевіряє",
            "порядок читання, переноси рядків",
            "і точність розпізнавання тексту.",
        ],
    )
    record_page(p_uk, "euro_cyrl", "uk", "Cyrl", "two_column", gt_uk)
    euro_cyrl_files.append(str(p_uk))

    euro_grek_files = []
    p_el = out_dir / "euro_grek_el_prose.png"
    gt_el = make_euro_prose_page(
        p_el,
        serif_latn,
        "Σημειώσεις για την Οπτική Αναγνώριση Χαρακτήρων",
        [
            [
                "Το απόγευμα στην παλιά βιβλιοθήκη επικρατούσε απόλυτη ησυχία.",
                "Οι σελίδες των βιβλίων περιείχαν τόνους και διαλυτικά: ά, έ, ή, ί,",
                "ό, ύ, ώ, ϊ, ϋ, καθώς και κεφαλαία γράμματα από το ελληνικό αλφάβητο.",
            ],
            [
                "«Η τοπική αναγνώριση κειμένου λειτουργεί χωρίς σύνδεση στο διαδίκτυο —",
                "εξήγησε ο μηχανικός — και προστατεύει πλήρως τα δεδομένα του χρήστη.»",
                "Μετράμε τη μνήμη, την ταχύτητα και την ακρίβεια ανά γλώσσα…",
            ],
            [
                "Η επιλεκτική λήψη πακέτων επιτρέπει στον καθένα να εγκαθιστά μόνο",
                "τα αλφάβητα που χρειάζεται, διατηρώντας μικρό το μέγεθος της εφαρμογής.",
            ],
        ],
        caption=[
            "Σημείωση: δοκιμαστική σελίδα στα ελληνικά με τόνους και διαλυτικά (Noto Serif).",
        ],
    )
    record_page(p_el, "euro_grek", "el", "Grek", "prose", gt_el)
    euro_grek_files.append(str(p_el))

    manifest["euro"]["latn"] = euro_latn_files
    manifest["euro"]["cyrl"] = euro_cyrl_files
    manifest["euro"]["grek"] = euro_grek_files

    for cap in (1600, 2048):
        ja_files = [
            out_dir / f"ja_vertical_dense_{cap}.png",
            out_dir / f"ja_bubbles_{cap}.png",
            out_dir / f"ja_mixed_furigana_{cap}.png",
        ]
        gt_ja0 = make_ja_vertical_dense(ja_files[0], cap, serif_jp)
        gt_ja1 = make_ja_bubbles(ja_files[1], cap, sans_jp)
        gt_ja2 = make_ja_mixed_furigana(ja_files[2], cap, sans_jp, serif_jp)
        manifest["ground_truth"][str(ja_files[0])] = gt_ja0
        manifest["ground_truth"][str(ja_files[1])] = gt_ja1
        manifest["ground_truth"][str(ja_files[2])] = gt_ja2
        if cap == 1600:
            record_page(ja_files[0], "ja", "ja", "Jpan", "vertical_dense", gt_ja0)
            record_page(ja_files[1], "ja", "ja", "Jpan", "bubbles", gt_ja1)
            record_page(ja_files[2], "ja", "ja", "Jpan", "mixed_furigana", gt_ja2)

        latn_files = [
            out_dir / f"latn_dense_{cap}.png",
            out_dir / f"latn_bubbles_{cap}.png",
        ]
        gt_l0 = make_latn_dense(latn_files[0], cap, sans_latn)
        gt_l1 = make_latn_bubbles(latn_files[1], cap, sans_latn)
        manifest["ground_truth"][str(latn_files[0])] = gt_l0
        manifest["ground_truth"][str(latn_files[1])] = gt_l1
        if cap == 1600:
            record_page(latn_files[0], "latn_en", "en", "Latn", "dense", gt_l0)
            record_page(latn_files[1], "latn_en", "en", "Latn", "bubbles", gt_l1)

        manifest["bench"][f"ja_{cap}"] = [str(p) for p in ja_files]
        manifest["bench"][f"latn_{cap}"] = [str(p) for p in latn_files]

    # Per-script pages (pure script content so only base + that script's recognizer loads).
    script_specs = {
        "Latn": (
            sans_latn,
            False,
            [
                "The quick brown fox jumps over the lazy dog.",
                "Optical character recognition works offline on mobile.",
                "Every sentence on this page uses only Latin letters.",
                "Benchmarking memory usage and inference latency cleanly.",
                "Modular language packs keep installation sizes minimal.",
            ],
        ),
        "Grek": (
            sans_latn,
            False,
            [
                "Αυτή είναι μια δοκιμαστική σελίδα για το ελληνικό αλφάβητο.",
                "Η τοπική αναγνώριση κειμένου λειτουργεί χωρίς διαδίκτυο.",
                "Ελέγχουμε ποια αρχεία φορτώνονται για την ελληνική γραφή.",
                "Η μέτρηση μεγέθους βοηθά στον σχεδιασμό πακέτων γλώσσας.",
                "Κάθε πρόταση περιέχει τόνους και καθαρούς χαρακτήρες.",
            ],
        ),
        "Jpan": (
            sans_jp,
            False,
            [
                "これは日本語の光学文字認識テストページです。",
                "ひらがな、カタカナ、漢字をバランスよく含めています。",
                "専用の認識モデルが読み込まれるかを確認します。",
                "オフライン環境でも高精度に文字を読み取れます。",
                "必要な言語パックだけを個別に取得する設計です。",
            ],
        ),
        "Kore": (
            sans_kr,
            False,
            [
                "이 페이지는 한국어 광학 문자 인식 테스트입니다.",
                "한글 문장이 전용 인식기에서 처리되는지 확인합니다.",
                "오프라인 환경에서도 빠르고 정확하게 작동해야 합니다.",
                "인식기 파일이 없을 때는 첫 번째 패스 결과를 유지합니다.",
                "언어팩별 용량을 측정하여 매니페스트를 설계합니다.",
            ],
        ),
        "Hani": (
            sans_sc,
            False,
            [
                "这是一个用于简体中文光学字符识别的测试页面。",
                "页面中的所有句子均采用标准现代汉语编写。",
                "用于验证中文专用识别模型与语言模型的加载。",
                "记录每个脚本所需的文件列表以及字节大小。",
                "按需下载语言包可以显著减少客户端存储占用。",
            ],
        ),
        "Arab": (
            sans_arab,
            True,
            [
                "هذه صفحة اختبار للتعرف الضوئي على الحروف العربية.",
                "تعمل المحركات المحلية بدون الحاجة إلى اتصال بالإنترنت.",
                "يتم قياس حجم ملفات النموذج لكل لغة على حدة.",
                "التحقق من اتجاه النص من اليمين إلى اليسار بدقة عالية.",
                "تصميم حزم اللغات يقلل من حجم التنزيل على الأجهزة.",
            ],
        ),
        "Cyrl": (
            sans_latn,
            False,
            [
                "Это тестовая страница для распознавания кириллицы.",
                "Локальный движок работает полностью без сети.",
                "Мы проверяем загрузку отдельной модели для каждого языка.",
                "Измеряем размер всех файлов и скорость обработки.",
                "Модульная загрузка языковых пакетов экономит память.",
            ],
        ),
        "Deva": (
            sans_deva,
            False,
            [
                "यह देवनागरी लिपि की पहचान के लिए एक परीक्षण पृष्ठ है।",
                "स्थानीय मॉडल बिना इंटरनेट के तेजी से काम करते हैं।",
                "प्रत्येक भाषा के लिए आवश्यक फाइलों का आकार मापा जाता है।",
                "सटीक पाठ पहचान के लिए भाषा मॉडल का उपयोग होता है।",
                "केवल चुनी गई भाषा का पैक डाउनलोड करना आसान है।",
            ],
        ),
        "Thai": (
            sans_thai,
            False,
            [
                "หน้านี้ใช้สำหรับทดสอบการรู้จำอักขระภาษาไทยแบบออฟไลน์",
                "ระบบจะโหลดโมเดลเฉพาะภาษาเมื่อพบข้อความภาษาไทย",
                "เราตรวจสอบรายการไฟล์และขนาดทั้งหมดของแต่ละชุดภาษา",
                "การดาวน์โหลดเฉพาะภาษาที่ต้องการช่วยประหยัดพื้นที่จัดเก็บ",
                "ผลการทดสอบจะถูกนำไปออกแบบโครงสร้างแพ็กภาษา",
            ],
        ),
    }

    for script, (font_obj, rtl, lines) in script_specs.items():
        p = out_dir / f"script_{script.lower()}.png"
        make_script_page(p, font_obj, lines, rtl=rtl)
        manifest["scripts"][script] = str(p)
        manifest["ground_truth"][str(p)] = "\n".join(lines)

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Generated pages in {out_dir} (manifest written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
