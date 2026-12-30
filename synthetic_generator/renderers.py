from __future__ import annotations

import random
import uuid
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from synthetic_generator.catalogs import (
    BUYER_COMPANIES,
    CITIES_DISTRICTS,
    ITEMS_BY_TYPE,
    MERCHANTS_BY_TYPE,
    STREETS,
    find_fonts,
    load_font,
)


def _fmt_tr(val: float) -> str:
    """Format float with Turkish comma decimal separator, e.g. 1234.50 -> '1.234,50'."""
    s = f"{val:,.2f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def _fmt_tr_plain(val: float) -> str:
    """Format float with comma decimal without thousands dot, e.g. 45.90 -> '45,90'."""
    return f"{val:.2f}".replace(".", ",")


def _generate_vkn(rng: random.Random) -> str:
    first = str(rng.randint(1, 9))
    rest = "".join(str(rng.randint(0, 9)) for _ in range(9))
    return first + rest


def generate_document_data(
    rng: random.Random,
    doc_type: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generate a mathematically consistent Turkish receipt/e-invoice.

    Returns:
        (ground_truth_schema_dict, render_meta_dict)
    """
    if doc_type is None:
        doc_type = rng.choices(
            ["market_fisi", "restoran_kafe", "akaryakit_fisi", "eczane_fisi", "e_fatura"],
            weights=[0.36, 0.20, 0.10, 0.09, 0.25],
            k=1,
        )[0]

    merchant = rng.choice(MERCHANTS_BY_TYPE[doc_type])
    city, district, vd_name = rng.choice(CITIES_DISTRICTS)
    street = rng.choice(STREETS)
    bldg_no = rng.randint(2, 185)
    vkn = _generate_vkn(rng)

    days_ago = rng.randint(1, 420)
    doc_date = date(2026, 12, 28) - timedelta(days=days_ago)
    tarih_iso = doc_date.strftime("%Y-%m-%d")
    tarih_tr = doc_date.strftime("%d.%m.%Y")
    saat = f"{rng.randint(8, 22):02d}:{rng.randint(0, 59):02d}"

    if doc_type == "e_fatura":
        prefix = rng.choice(["GIB", "FAT", "EFT", "TRN"])
        fis_no = f"{prefix}{doc_date.year}{rng.randint(100000000, 999999999)}"
        n_items = rng.randint(2, 6)
    elif doc_type == "akaryakit_fisi":
        fis_no = f"{rng.randint(1000, 9999):04d}"
        n_items = rng.randint(1, 3)
    else:
        fis_no = f"{rng.randint(1, 9999):04d}"
        n_items = rng.randint(3, 8) if doc_type == "market_fisi" else rng.randint(2, 6)

    pool = list(ITEMS_BY_TYPE[doc_type])
    rng.shuffle(pool)
    chosen = pool[: min(n_items, len(pool))]

    kalemler_gt: List[Dict[str, Any]] = []
    kalemler_render: List[Dict[str, Any]] = []
    kdv_total = 0.0
    grand_total = 0.0

    for name, p_min, p_max, kdv_rate, allows_multi in chosen:
        if doc_type == "akaryakit_fisi" and "(LT)" in name:
            qty = round(rng.uniform(12.0, 52.0), 2)
            unit_price = round(rng.uniform(p_min, p_max), 2)
            line_total = round(qty * unit_price, 2)
        else:
            qty = rng.randint(1, 4) if (allows_multi and rng.random() < 0.40) else 1
            unit_price = round(rng.uniform(p_min, p_max), 2)
            line_total = round(qty * unit_price, 2)

        # Turkish retail prices are KDV-inclusive: KDV = gross - gross / (1 + rate)
        line_kdv = round(line_total - (line_total / (1.0 + kdv_rate / 100.0)), 2)
        line_net = round(line_total - line_kdv, 2)

        kalemler_gt.append(
            {
                "urun": name,
                "adet": qty,
                "kdv_orani": kdv_rate,
                "tutar": line_total,
            }
        )
        kalemler_render.append(
            {
                "urun": name,
                "adet": qty,
                "birim_fiyat": unit_price,
                "kdv_orani": kdv_rate,
                "net": line_net,
                "kdv": line_kdv,
                "tutar": line_total,
            }
        )
        kdv_total += line_kdv
        grand_total += line_total

    kdv_total = round(kdv_total, 2)
    grand_total = round(grand_total, 2)
    ara_toplam = round(grand_total - kdv_total, 2)

    gt = {
        "belge_turu": doc_type,
        "satici_adi": merchant,
        "vkn_tckn": vkn,
        "tarih": tarih_iso,
        "fis_no": fis_no,
        "kalemler": kalemler_gt,
        "toplam_kdv": kdv_total,
        "genel_toplam": grand_total,
    }

    meta = {
        "address": f"{street} No:{bldg_no} {district}/{city}",
        "vd_name": vd_name,
        "tarih_tr": tarih_tr,
        "saat": saat,
        "ara_toplam": ara_toplam,
        "kalemler_render": kalemler_render,
        "payment_method": rng.choice(["KREDİ KARTI", "NAKİT", "TEMASSIZ KART"]),
        "z_no": f"{rng.randint(10, 480):04d}",
        "eku_no": f"{rng.randint(1, 5):04d}",
        "ettn": str(uuid.UUID(int=rng.getrandbits(128))).upper(),
        "buyer": rng.choice(BUYER_COMPANIES),
        "buyer_vkn": _generate_vkn(rng),
    }
    return gt, meta


def _wrap_text_to_chars(text: str, width: int) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    curr = words[0]
    for w in words[1:]:
        if len(curr) + 1 + len(w) <= width:
            curr += " " + w
        else:
            lines.append(curr)
            curr = w
    lines.append(curr)
    return lines


def render_thermal_receipt(
    doc: Dict[str, Any],
    meta: Dict[str, Any],
    rng: random.Random,
    fonts: Optional[Dict[str, str]] = None,
) -> Image.Image:
    """Render an authentic Turkish POS thermal receipt."""
    fonts = fonts or find_fonts()
    f_reg = load_font(fonts["mono"], 20)
    f_bold = load_font(fonts["mono_bold"], 21)
    f_title = load_font(fonts["mono_bold"], 24)

    char_w = 42
    lines: List[Tuple[str, str, str]] = []  # (text, align: 'l'|'c'|'lr', style: 'reg'|'bold'|'title')

    # Header
    for ln in _wrap_text_to_chars(doc["satici_adi"].upper(), 34):
        lines.append((ln, "c", "title"))
    for ln in _wrap_text_to_chars(meta["address"].upper(), 38):
        lines.append((ln, "c", "reg"))
    lines.append((f"{meta['vd_name']}  VKN: {doc['vkn_tckn']}", "c", "reg"))
    lines.append(("-" * char_w, "c", "reg"))

    # Meta rows
    lines.append((f"TARİH : {meta['tarih_tr']}|SAAT : {meta['saat']}", "lr", "reg"))
    lines.append((f"FİŞ NO: {doc['fis_no']}|Z NO : {meta['z_no']}", "lr", "reg"))
    lines.append(("*" * char_w, "c", "reg"))

    # Line items
    for item in meta["kalemler_render"]:
        qty = item["adet"]
        name = item["urun"]
        kdv_tag = f"%{int(item['kdv_orani']):02d}"
        price_str = f"*{_fmt_tr_plain(item['tutar'])}"

        if qty != 1:
            qty_str = f"{qty:g} ADET x {_fmt_tr_plain(item['birim_fiyat'])}"
            if doc["belge_turu"] == "akaryakit_fisi" and "(LT)" in name:
                qty_str = f"{qty:.2f} LT x {_fmt_tr_plain(item['birim_fiyat'])}"
            lines.append((f"  {qty_str}", "l", "reg"))

        left_max = char_w - len(kdv_tag) - len(price_str) - 3
        name_short = name[:left_max]
        left_part = f"{name_short:<{left_max}} {kdv_tag}"
        lines.append((f"{left_part}|{price_str}", "lr", "reg"))

    lines.append(("-" * char_w, "c", "reg"))

    # Totals
    lines.append((f"TOPKDV|*{_fmt_tr_plain(doc['toplam_kdv'])}", "lr", "bold"))
    lines.append((f"TOPLAM|*{_fmt_tr_plain(doc['genel_toplam'])}", "lr", "title"))
    lines.append(("-" * char_w, "c", "reg"))

    # Payment
    lines.append((f"{meta['payment_method']}|*{_fmt_tr_plain(doc['genel_toplam'])}", "lr", "reg"))
    lines.append(("", "c", "reg"))
    lines.append(("TEŞEKKÜR EDERİZ", "c", "bold"))
    lines.append((f"EKÜ NO: {meta['eku_no']}   MALİ DEĞERİ YOKTUR (TEST)", "c", "reg"))
    lines.append(("*" * char_w, "c", "reg"))

    # Measure & draw
    pad_x = 32
    pad_y = 34
    line_heights = {"reg": 28, "bold": 30, "title": 35}
    total_h = pad_y * 2 + sum(line_heights[st] for _, _, st in lines)
    img_w = 580

    paper_color = (rng.randint(246, 253), rng.randint(245, 251), rng.randint(240, 248))
    img = Image.new("RGB", (img_w, total_h), paper_color)
    draw = ImageDraw.Draw(img)
    ink = (rng.randint(26, 48), rng.randint(26, 46), rng.randint(28, 48))

    y = pad_y
    for text, align, style in lines:
        font = f_title if style == "title" else (f_bold if style == "bold" else f_reg)
        lh = line_heights[style]
        if align == "c":
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            draw.text(((img_w - tw) / 2, y), text, fill=ink, font=font)
        elif align == "lr":
            left, right = text.split("|", 1)
            draw.text((pad_x, y), left, fill=ink, font=font)
            rb = draw.textbbox((0, 0), right, font=font)
            rw = rb[2] - rb[0]
            draw.text((img_w - pad_x - rw, y), right, fill=ink, font=font)
        else:
            draw.text((pad_x, y), text, fill=ink, font=font)
        y += lh

    return img


def render_einvoice(
    doc: Dict[str, Any],
    meta: Dict[str, Any],
    rng: random.Random,
    fonts: Optional[Dict[str, str]] = None,
) -> Image.Image:
    """Render an authentic Turkish corporate e-Fatura (e-Invoice) layout."""
    fonts = fonts or find_fonts()
    f_xs = load_font(fonts["sans"], 14)
    f_sm = load_font(fonts["sans"], 16)
    f_sm_b = load_font(fonts["sans_bold"], 16)
    f_md = load_font(fonts["sans_bold"], 19)
    f_lg = load_font(fonts["sans_bold"], 26)

    w = 880
    items = meta["kalemler_render"]
    row_h = 44
    h = 440 + len(items) * row_h + 185

    img = Image.new("RGB", (w, h), (253, 253, 252))
    draw = ImageDraw.Draw(img)
    ink = (28, 34, 42)
    muted = (86, 96, 108)
    accent = rng.choice([(19, 78, 128), (22, 92, 68), (52, 64, 84), (138, 42, 42)])
    border = (198, 205, 214)

    # Top accent bar
    draw.rectangle([0, 0, w, 12], fill=accent)

    # Seller block (left)
    draw.text((40, 34), doc["satici_adi"], fill=accent, font=f_md)
    draw.text((40, 64), meta["address"], fill=muted, font=f_sm)
    draw.text((40, 88), f"Vergi Dairesi: {meta['vd_name']}", fill=muted, font=f_sm)
    draw.text((40, 112), f"VKN: {doc['vkn_tckn']}", fill=ink, font=f_sm_b)

    # e-FATURA badge (right)
    draw.rectangle([620, 34, w - 40, 102], fill=(241, 245, 249), outline=accent, width=2)
    tb = draw.textbbox((0, 0), "e-FATURA", font=f_lg)
    draw.text((620 + (220 - (tb[2] - tb[0])) / 2, 50), "e-FATURA", fill=accent, font=f_lg)

    # Divider
    draw.line([(40, 152), (w - 40, 152)], fill=border, width=2)

    # Buyer (left) & Invoice meta table (right)
    draw.text((40, 168), "SAYIN", fill=muted, font=f_sm_b)
    draw.text((40, 192), meta["buyer"], fill=ink, font=f_sm_b)
    draw.text((40, 216), f"Alıcı VKN: {meta['buyer_vkn']}", fill=muted, font=f_sm)
    draw.text((40, 248), f"ETTN: {meta['ettn']}", fill=muted, font=f_xs)

    meta_x0, meta_x1 = 520, w - 40
    meta_rows = [
        ("Fatura No", doc["fis_no"]),
        ("Fatura Tarihi", meta["tarih_tr"]),
        ("Düzenleme Saati", meta["saat"]),
        ("Senaryo", "TICARIFATURA"),
    ]
    my = 168
    for label, val in meta_rows:
        draw.rectangle([meta_x0, my, meta_x1, my + 28], outline=border, width=1)
        draw.rectangle([meta_x0, my, meta_x0 + 135, my + 28], fill=(243, 246, 249), outline=border, width=1)
        draw.text((meta_x0 + 8, my + 5), label, fill=ink, font=f_xs)
        draw.text((meta_x0 + 145, my + 5), val, fill=ink, font=f_xs)
        my += 28

    # Line item table header
    ty = 312
    cols = [40, 405, 485, 595, 675, w - 40]
    headers = ["Ürün / Hizmet", "Adet", "Birim Fiyat", "KDV %", "Tutar (TL)"]
    draw.rectangle([cols[0], ty, cols[-1], ty + 36], fill=accent)
    for idx, h_text in enumerate(headers):
        cx = cols[idx] + 10
        draw.text((cx, ty + 9), h_text, fill=(255, 255, 255), font=f_sm_b)

    ty += 36
    for i, item in enumerate(items):
        bg = (255, 255, 255) if i % 2 == 0 else (247, 249, 251)
        draw.rectangle([cols[0], ty, cols[-1], ty + row_h], fill=bg, outline=border, width=1)
        for c in cols[1:-1]:
            draw.line([(c, ty), (c, ty + row_h)], fill=border, width=1)

        name = item["urun"]
        if len(name) > 40:
            name = name[:39] + "…"
        draw.text((cols[0] + 10, ty + 13), name, fill=ink, font=f_sm)
        draw.text((cols[1] + 16, ty + 13), f"{item['adet']:g}", fill=ink, font=f_sm)
        draw.text((cols[2] + 10, ty + 13), _fmt_tr(item["birim_fiyat"]), fill=ink, font=f_sm)
        draw.text((cols[3] + 16, ty + 13), f"%{int(item['kdv_orani'])}", fill=ink, font=f_sm)
        amt = _fmt_tr(item["tutar"])
        ab = draw.textbbox((0, 0), amt, font=f_sm_b)
        draw.text((cols[5] - 12 - (ab[2] - ab[0]), ty + 13), amt, fill=ink, font=f_sm_b)
        ty += row_h

    # Summary box (bottom right)
    sy = ty + 24
    sx0, sx1 = 520, w - 40
    sum_rows = [
        ("Ara Toplam (KDV Hariç)", f"{_fmt_tr(meta['ara_toplam'])} TL", False),
        ("Hesaplanan KDV", f"{_fmt_tr(doc['toplam_kdv'])} TL", False),
        ("Ödenecek Tutar", f"{_fmt_tr(doc['genel_toplam'])} TL", True),
    ]
    for label, val, highlight in sum_rows:
        rh = 38 if highlight else 32
        fill = accent if highlight else (246, 248, 250)
        fg = (255, 255, 255) if highlight else ink
        draw.rectangle([sx0, sy, sx1, sy + rh], fill=fill, outline=border, width=1)
        draw.text((sx0 + 12, sy + (9 if highlight else 7)), label, fill=fg, font=f_sm_b if highlight else f_sm)
        vb = draw.textbbox((0, 0), val, font=f_sm_b)
        draw.text((sx1 - 12 - (vb[2] - vb[0]), sy + (9 if highlight else 7)), val, fill=fg, font=f_sm_b)
        sy += rh

    # Footer
    draw.text(
        (40, h - 42),
        "Bu belge sentetik eğitim/test verisidir. Mali değeri yoktur. (Turkish Receipt VLM)",
        fill=muted,
        font=f_xs,
    )
    return img


def render_document(
    doc: Dict[str, Any],
    meta: Dict[str, Any],
    rng: random.Random,
    fonts: Optional[Dict[str, str]] = None,
) -> Image.Image:
    if doc["belge_turu"] == "e_fatura":
        return render_einvoice(doc, meta, rng, fonts=fonts)
    return render_thermal_receipt(doc, meta, rng, fonts=fonts)
