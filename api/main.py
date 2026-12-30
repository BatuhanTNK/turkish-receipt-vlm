from __future__ import annotations

import io
import os
import time
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps

from src.schema import USER_PROMPT, extract_json_block, validate_receipt

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
ADAPTER_DIR = os.environ.get("MODEL_DIR", "")

app = FastAPI(
    title="Turkish Receipt & e-Invoice VLM API",
    description="Extracts structured JSON from Turkish thermal receipts and e-invoices with deterministic arithmetic validation.",
    version="1.0.0",
)

_MODEL_STATE: Dict[str, Any] = {
    "loaded": False,
    "model": None,
    "processor": None,
}


def _load_model() -> None:
    """Lazy-load Qwen2.5-VL-3B (optionally with a fine-tuned LoRA adapter)."""
    if _MODEL_STATE["loaded"]:
        return

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device_map = "auto" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (
        torch.float16 if torch.cuda.is_available() else torch.float32
    )

    processor = AutoProcessor.from_pretrained(ADAPTER_DIR if (ADAPTER_DIR and os.path.isdir(ADAPTER_DIR)) else BASE_MODEL)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map=device_map,
    )

    if ADAPTER_DIR and os.path.isdir(ADAPTER_DIR):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, ADAPTER_DIR)

    model.eval()
    _MODEL_STATE["model"] = model
    _MODEL_STATE["processor"] = processor
    _MODEL_STATE["loaded"] = True


def _run_inference(image: Image.Image, max_new_tokens: int = 512) -> str:
    import torch

    _load_model()
    model = _MODEL_STATE["model"]
    processor = _MODEL_STATE["processor"]

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": USER_PROMPT},
            ],
        }
    ]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt_text], images=[image], padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated)]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return decoded[0] if decoded else ""


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "base_model": BASE_MODEL,
        "adapter_dir": ADAPTER_DIR or None,
        "model_loaded": _MODEL_STATE["loaded"],
    }


@app.post("/extract")
async def extract_receipt(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Boş dosya gönderildi.")

    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz görsel dosyası: {exc}")

    t0 = time.perf_counter()
    try:
        raw_text = _run_inference(image)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model çıkarım hatası: {exc}")

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    parsed: Optional[Dict[str, Any]] = extract_json_block(raw_text)

    if parsed is None:
        return {
            "success": False,
            "data": None,
            "validation": {
                "tutarlilik_dogrulamasi": False,
                "uyarilar": ["Model çıktısı geçerli JSON olarak ayrıştırılamadı."],
                "kalem_toplami": 0.0,
            },
            "raw_output": raw_text,
            "elapsed_ms": elapsed_ms,
        }

    validation = validate_receipt(parsed)
    return {
        "success": True,
        "data": {**parsed, "tutarlilik_dogrulamasi": validation["tutarlilik_dogrulamasi"]},
        "validation": validation,
        "raw_output": raw_text,
        "elapsed_ms": elapsed_ms,
    }
