from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

USER_PROMPT = (
    "Bu Türkçe fiş veya e-fatura fotoğrafını dikkatlice incele ve bilgileri "
    "sadece geçerli JSON formatında çıkar; başka hiçbir açıklama ekleme. "
    "Şema: "
    '{"belge_turu": "market_fisi | restoran_kafe | akaryakit_fisi | eczane_fisi | e_fatura | diger", '
    '"satici_adi": "...", '
    '"vkn_tckn": "10 veya 11 haneli numara ya da null", '
    '"tarih": "YYYY-AA-GG ya da null", '
    '"fis_no": "...", '
    '"kalemler": [{"urun": "...", "adet": 1, "kdv_orani": 1, "tutar": 0.0}], '
    '"toplam_kdv": 0.0, '
    '"genel_toplam": 0.0}'
)

DOC_TYPES = (
    "market_fisi",
    "restoran_kafe",
    "akaryakit_fisi",
    "eczane_fisi",
    "e_fatura",
    "diger",
)


class ReceiptItem(BaseModel):
    urun: str
    adet: float = Field(default=1.0, ge=0.0)
    kdv_orani: Optional[int] = Field(default=None)
    tutar: float = Field(ge=0.0)


class ReceiptExtraction(BaseModel):
    belge_turu: str = "diger"
    satici_adi: str = ""
    vkn_tckn: Optional[str] = None
    tarih: Optional[str] = None
    fis_no: Optional[str] = None
    kalemler: List[ReceiptItem] = Field(default_factory=list)
    toplam_kdv: float = Field(default=0.0, ge=0.0)
    genel_toplam: float = Field(default=0.0, ge=0.0)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    # Handle Turkish decimal formatting like "1.234,56" or "45,90"
    s = re.sub(r"[^\d,.\-]", "", s)
    if not s:
        return default
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return default


def extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    """Parse raw JSON or JSON embedded inside markdown fences / prose."""
    if not text:
        return None
    cleaned = text.strip()

    # Direct parse first
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence:
        try:
            obj = json.loads(fence.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Fallback: outermost {...} block
    brace = re.search(r"\{[\s\S]*\}", cleaned)
    if brace:
        try:
            obj = json.loads(brace.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    return None


def validate_receipt(data: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic business-rule & arithmetic guardrail for extracted receipts.

    Returns:
        {
            "tutarlilik_dogrulamasi": bool,
            "uyarilar": list[str],
            "kalem_toplami": float,
        }
    """
    uyarilar: List[str] = []

    if not isinstance(data, dict):
        return {
            "tutarlilik_dogrulamasi": False,
            "uyarilar": ["Çıktı geçerli bir JSON nesnesi değil."],
            "kalem_toplami": 0.0,
        }

    # 1) Belge türü kontrolü
    belge_turu = str(data.get("belge_turu") or "").strip().lower()
    if belge_turu not in DOC_TYPES:
        uyarilar.append(f"Tanımlanmayan belge_turu: '{belge_turu}'")

    # 2) VKN / TCKN format kontrolü (10 veya 11 hane rakam)
    vkn = data.get("vkn_tckn")
    if vkn not in (None, "", "null"):
        vkn_str = str(vkn).strip()
        if not re.fullmatch(r"\d{10,11}", vkn_str):
            uyarilar.append(
                f"Geçersiz VKN/TCKN formatı: '{vkn_str}' (10 veya 11 rakam beklenir)."
            )

    # 3) Tarih ISO format kontrolü (YYYY-MM-DD)
    tarih = data.get("tarih")
    if tarih not in (None, "", "null"):
        tarih_str = str(tarih).strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", tarih_str):
            uyarilar.append(
                f"Geçersiz tarih formatı: '{tarih_str}' (YYYY-AA-GG beklenir)."
            )
        else:
            try:
                datetime.strptime(tarih_str, "%Y-%m-%d")
            except ValueError:
                uyarilar.append(f"Geçersiz takvim tarihi: '{tarih_str}'.")

    # 4) Kalem toplamı vs Genel Toplam aritmetik kontrolü
    kalemler = data.get("kalemler")
    kalem_toplami = 0.0
    if isinstance(kalemler, list):
        for idx, item in enumerate(kalemler):
            if not isinstance(item, dict):
                uyarilar.append(f"Kalem #{idx + 1} nesne formatında değil.")
                continue
            tutar = _safe_float(item.get("tutar"), -1.0)
            if tutar < 0:
                uyarilar.append(f"Kalem #{idx + 1} tutarı negatif veya geçersiz.")
            else:
                kalem_toplami += tutar
    else:
        uyarilar.append("kalemler alanı liste formatında değil.")

    kalem_toplami = round(kalem_toplami, 2)
    genel_toplam = round(_safe_float(data.get("genel_toplam"), -1.0), 2)
    toplam_kdv = round(_safe_float(data.get("toplam_kdv"), -1.0), 2)

    if genel_toplam < 0:
        uyarilar.append("genel_toplam negatif veya geçersiz.")
    else:
        if isinstance(kalemler, list) and len(kalemler) > 0:
            tol = max(0.50, genel_toplam * 0.015)
            diff = abs(kalem_toplami - genel_toplam)
            if diff > tol:
                uyarilar.append(
                    f"Aritmetik uyumsuzluk: kalem toplamı {kalem_toplami:.2f} TL, "
                    f"genel toplam {genel_toplam:.2f} TL (fark: {diff:.2f} TL, tolerans: {tol:.2f} TL)."
                )

    # 5) KDV mantık kontrolü (0 <= toplam_kdv <= genel_toplam * 0.25)
    if toplam_kdv < 0:
        uyarilar.append("toplam_kdv negatif veya geçersiz.")
    elif genel_toplam > 0 and toplam_kdv > genel_toplam * 0.25 + 0.05:
        uyarilar.append(
            f"KDV tutarsızlığı: toplam_kdv ({toplam_kdv:.2f} TL), genel toplamın %25'ini aşıyor."
        )

    return {
        "tutarlilik_dogrulamasi": len(uyarilar) == 0,
        "uyarilar": uyarilar,
        "kalem_toplami": kalem_toplami,
    }
