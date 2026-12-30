from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import gradio as gr
from PIL import Image

# Ensure repo root is importable on Hugging Face Spaces
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.schema import USER_PROMPT, extract_json_block, validate_receipt

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
ADAPTER_DIR = os.environ.get("MODEL_DIR", "")

_STATE: Dict[str, Any] = {"loaded": False, "model": None, "processor": None}


def _ensure_model() -> None:
    if _STATE["loaded"]:
        return
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (
        torch.float16 if torch.cuda.is_available() else torch.float32
    )
    processor = AutoProcessor.from_pretrained(ADAPTER_DIR if (ADAPTER_DIR and os.path.isdir(ADAPTER_DIR)) else BASE_MODEL)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else "cpu",
    )
    if ADAPTER_DIR and os.path.isdir(ADAPTER_DIR):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()
    _STATE.update({"loaded": True, "model": model, "processor": processor})


def analyze_document(image: Image.Image) -> Tuple[str, str, str]:
    if image is None:
        return "Lütfen bir fiş veya e-fatura fotoğrafı yükleyin.", "{}", "⚠️ Görsel yüklenmedi"

    import torch

    img = image.convert("RGB")
    img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

    _ensure_model()
    model = _STATE["model"]
    processor = _STATE["processor"]

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[img], padding=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    trimmed = [o[len(i) :] for i, o in zip(inputs.input_ids, out)]
    raw_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    parsed = extract_json_block(raw_text)
    if parsed is None:
        return f"JSON ayrıştırılamadı.\n\nHam çıktı:\n{raw_text}", "{}", "❌ Geçersiz JSON"

    val = validate_receipt(parsed)
    parsed["tutarlilik_dogrulamasi"] = val["tutarlilik_dogrulamasi"]

    summary = (
        f"**Belge Türü:** `{parsed.get('belge_turu', '-')}`  \n"
        f"**Satıcı:** {parsed.get('satici_adi', '-')}  \n"
        f"**VKN / TCKN:** `{parsed.get('vkn_tckn', '-')}`  \n"
        f"**Tarih:** `{parsed.get('tarih', '-')}`  \n"
        f"**Toplam KDV:** **{parsed.get('toplam_kdv', 0)} TL**  \n"
        f"**Genel Toplam:** **{parsed.get('genel_toplam', 0)} TL**  \n"
        f"**Kalem Sayısı:** {len(parsed.get('kalemler') or [])} (toplam: {val['kalem_toplami']:.2f} TL)"
    )

    if val["tutarlilik_dogrulamasi"]:
        badge = "✅ Matematiksel & Format Tutarlılığı DOĞRULANDI"
    else:
        badge = "⚠️ Uyarılar:\n- " + "\n- ".join(val["uyarilar"])

    return summary, json.dumps(parsed, ensure_ascii=False, indent=2), badge


examples_dir = ROOT / "samples" / "images"
example_files = [[str(p)] for p in sorted(examples_dir.glob("*.jpg"))[:4]] if examples_dir.exists() else []

with gr.Blocks(title="Turkish Receipt & e-Invoice VLM", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🧾 Turkish Receipt & e-Invoice Document VLM
        Upload a Turkish thermal receipt (`market_fisi`, `restoran_kafe`, `akaryakit_fisi`, `eczane_fisi`) or corporate `e-Fatura`.
        Fine-tuned **`Qwen2.5-VL-3B-Instruct`** extracts structured JSON and runs deterministic **arithmetic & VKN/date validation**.
        """
    )
    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="pil", label="Fiş / e-Fatura Fotoğrafı")
            run_btn = gr.Button("Analiz Et (Extract JSON)", variant="primary")
            if example_files:
                gr.Examples(examples=example_files, inputs=img_input, label="Örnek Sentetik Belgeler")
        with gr.Column():
            badge_out = gr.Markdown(label="Doğrulama Durumu")
            summary_out = gr.Markdown(label="Özet")
            json_out = gr.Code(language="json", label="Yapılandırılmış JSON Çıktısı")

    run_btn.click(fn=analyze_document, inputs=img_input, outputs=[summary_out, json_out, badge_out])

if __name__ == "__main__":
    demo.launch()
