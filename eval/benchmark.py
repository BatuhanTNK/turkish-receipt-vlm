from __future__ import annotations

import difflib
import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from src.schema import _safe_float, extract_json_block, validate_receipt


def _norm_text(s: Any) -> str:
    if s is None:
        return ""
    text = str(s).replace("İ", "i").replace("I", "ı").lower()
    tr_map = str.maketrans(
        {"ı": "i", "ş": "s", "ğ": "g", "ü": "u", "ö": "o", "ç": "c", "â": "a", "î": "i", "û": "u"}
    )
    text = text.translate(tr_map)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _num_close(pred: Any, gold: Any, abs_tol: float, rel_tol: float) -> bool:
    if gold is None or gold == "":
        return pred in (None, "", 0, 0.0)
    pv = _safe_float(pred, float("nan"))
    gv = _safe_float(gold, float("nan"))
    if pv != pv or gv != gv:  # NaN check
        return False
    tol = max(abs_tol, abs(gv) * rel_tol)
    return abs(pv - gv) <= tol


def _line_item_counts(
    pred_items: List[Dict[str, Any]],
    gold_items: List[Dict[str, Any]],
    name_thresh: float = 0.65,
) -> Tuple[int, int, int]:
    """Greedy bipartite matching on normalized product name similarity + price closeness."""
    pred_clean = [x for x in (pred_items or []) if isinstance(x, dict)]
    gold_clean = [x for x in (gold_items or []) if isinstance(x, dict)]

    if not gold_clean and not pred_clean:
        return 0, 0, 0

    matched_gold = set()
    tp = 0

    for p in pred_clean:
        pn = _norm_text(p.get("urun", ""))
        pp = _safe_float(p.get("tutar"), -1.0)
        best_j = -1
        best_score = -1.0

        for j, g in enumerate(gold_clean):
            if j in matched_gold:
                continue
            gn = _norm_text(g.get("urun", ""))
            gp = _safe_float(g.get("tutar"), -1.0)
            sim = difflib.SequenceMatcher(None, pn, gn).ratio() if (pn or gn) else 1.0
            price_ok = _num_close(pp, gp, abs_tol=0.50, rel_tol=0.02) if (pp >= 0 and gp >= 0) else False
            if sim >= name_thresh and price_ok:
                score = sim + 0.25
                if score > best_score:
                    best_score = score
                    best_j = j

        if best_j >= 0:
            matched_gold.add(best_j)
            tp += 1

    fp = len(pred_clean) - tp
    fn = len(gold_clean) - tp
    return tp, fp, fn


def evaluate_predictions(
    raw_predictions: List[str],
    ground_truths: List[Dict[str, Any] | str],
) -> Dict[str, float]:
    """Evaluate raw model text outputs against ground-truth Turkish receipt dicts."""
    assert len(raw_predictions) == len(ground_truths), "Prediction and ground truth lengths must match."
    n = len(ground_truths)
    if n == 0:
        return {
            "n_samples": 0,
            "valid_json_rate": 0.0,
            "exact_match_belge_turu": 0.0,
            "exact_match_vkn": 0.0,
            "exact_match_tarih": 0.0,
            "genel_toplam_acc": 0.0,
            "toplam_kdv_acc": 0.0,
            "line_item_precision": 0.0,
            "line_item_recall": 0.0,
            "line_item_f1": 0.0,
            "math_consistency_rate": 0.0,
        }

    valid_json = 0
    bt_ok = 0
    vkn_ok = 0
    vkn_total = 0
    tarih_ok = 0
    tarih_total = 0
    total_ok = 0
    kdv_ok = 0
    math_ok = 0
    sum_tp = 0
    sum_fp = 0
    sum_fn = 0

    for raw_pred, gt_raw in zip(raw_predictions, ground_truths):
        gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
        pred = extract_json_block(raw_pred) if isinstance(raw_pred, str) else raw_pred

        gold_vkn = gt.get("vkn_tckn")
        if gold_vkn not in (None, "", "null"):
            vkn_total += 1
        gold_tarih = gt.get("tarih")
        if gold_tarih not in (None, "", "null"):
            tarih_total += 1

        if not isinstance(pred, dict):
            # Missing prediction counts all gold items as FN
            sum_fn += len(gt.get("kalemler") or [])
            continue

        valid_json += 1

        if str(pred.get("belge_turu") or "").strip().lower() == str(gt.get("belge_turu") or "").strip().lower():
            bt_ok += 1

        if gold_vkn not in (None, "", "null"):
            if str(pred.get("vkn_tckn") or "").strip() == str(gold_vkn).strip():
                vkn_ok += 1

        if gold_tarih not in (None, "", "null"):
            if str(pred.get("tarih") or "").strip() == str(gold_tarih).strip():
                tarih_ok += 1

        if _num_close(pred.get("genel_toplam"), gt.get("genel_toplam"), abs_tol=0.10, rel_tol=0.005):
            total_ok += 1

        if _num_close(pred.get("toplam_kdv"), gt.get("toplam_kdv"), abs_tol=0.10, rel_tol=0.01):
            kdv_ok += 1

        val_res = validate_receipt(pred)
        if val_res["tutarlilik_dogrulamasi"]:
            math_ok += 1

        tp, fp, fn = _line_item_counts(pred.get("kalemler") or [], gt.get("kalemler") or [])
        sum_tp += tp
        sum_fp += fp
        sum_fn += fn

    precision = sum_tp / (sum_tp + sum_fp) if (sum_tp + sum_fp) > 0 else 0.0
    recall = sum_tp / (sum_tp + sum_fn) if (sum_tp + sum_fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "n_samples": float(n),
        "valid_json_rate": round((valid_json / n) * 100.0, 2),
        "exact_match_belge_turu": round((bt_ok / n) * 100.0, 2),
        "exact_match_vkn": round((vkn_ok / vkn_total) * 100.0, 2) if vkn_total > 0 else 0.0,
        "exact_match_tarih": round((tarih_ok / tarih_total) * 100.0, 2) if tarih_total > 0 else 0.0,
        "genel_toplam_acc": round((total_ok / n) * 100.0, 2),
        "toplam_kdv_acc": round((kdv_ok / n) * 100.0, 2),
        "line_item_precision": round(precision * 100.0, 2),
        "line_item_recall": round(recall * 100.0, 2),
        "line_item_f1": round(f1 * 100.0, 2),
        "math_consistency_rate": round((math_ok / n) * 100.0, 2),
    }


def format_comparison_markdown(
    baseline_metrics: Dict[str, float],
    finetuned_metrics: Dict[str, float],
) -> str:
    """Render a clean GitHub-ready Before vs. After Markdown benchmark table."""
    rows = [
        ("Valid JSON Rate (%)", "valid_json_rate"),
        ("Document Type Exact Match (%)", "exact_match_belge_turu"),
        ("VKN / TCKN Exact Match (%)", "exact_match_vkn"),
        ("Date Exact Match (%)", "exact_match_tarih"),
        ("Grand Total Accuracy (±0.10 TL / ±0.5%) (%)", "genel_toplam_acc"),
        ("Total KDV Accuracy (±0.10 TL / ±1.0%) (%)", "toplam_kdv_acc"),
        ("Line-Item F1 Score (%)", "line_item_f1"),
        ("Arithmetic / Rule Consistency (%)", "math_consistency_rate"),
    ]

    lines = [
        "| Metric | Baseline (`Qwen2.5-VL-3B`) | Fine-Tuned (QLoRA) | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for label, key in rows:
        b = float(baseline_metrics.get(key, 0.0))
        f = float(finetuned_metrics.get(key, 0.0))
        delta = f - b
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {label} | {b:.1f}% | **{f:.1f}%** | {sign}{delta:.1f} pp |")
    return "\n".join(lines)
