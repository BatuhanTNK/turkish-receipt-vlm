# 🧾 Turkish Receipt & e-Invoice VLM (`Qwen2.5-VL-3B-Instruct`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BatuhanTNK/turkish-receipt-vlm/blob/main/notebooks/colab_train_turkish_receipt_vlm.ipynb)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![License MIT](https://img.shields.io/badge/License-MIT-green)

End-to-end **Document Vision-Language Model (VLM)** pipeline that extracts structured JSON from Turkish thermal POS receipts (`market_fisi`, `restoran_kafe`, `akaryakit_fisi`, `eczane_fisi`) and corporate **e-Fatura** documents — complete with a **synthetic Turkish data & camera-augmentation generator**, **CORD-v2 hybrid training**, **deterministic arithmetic/VKN guardrails**, **Before vs. After benchmarking**, **FastAPI/Docker serving**, and a **Hugging Face Spaces (Gradio)** demo.

> **Türkçe Özet:** Bu proje, hazır OCR + Regex kurallarının buruşuk/eğik fişlerde bozulma sorununu çözmek için `Qwen2.5-VL-3B-Instruct` modelini **QLoRA** ile ince ayar (fine-tune) yapan uçtan uca bir yapay zeka portföy projesidir. Model çıktısı Python tabanlı **VKN/tarih/KDV/aritmetik tutarlılık doğrulayıcısından** geçirilerek muhasebe ve fintech sistemlerine hazır JSON üretir.

---

## Architecture

```mermaid
flowchart LR
    A["Synthetic TR Generator\n(POS Slips + e-Fatura)"] --> C["Unified Turkish JSON\nDataset Builder"]
    B["CORD-v2 Real\nCamera Receipts"] --> C
    C --> D["QLoRA Fine-Tuning\n(Qwen2.5-VL-3B / Colab L4)"]
    D --> E["Before vs. After\nBenchmark Suite"]
    D --> F["FastAPI + Docker\n/ HF Spaces Gradio"]
    F --> G["Deterministic Guardrail\n(VKN / Date / Sum Check)"]
    G --> H["Accounting-Ready JSON"]
```

---

## Repository Structure

```text
turkish-receipt-vlm/
├── synthetic_generator/     # Turkish thermal receipt & e-Fatura generator + camera augmentations
│   ├── catalogs.py          # Merchants, 80+ TR products, KDV rates (1/10/20%), cross-platform fonts
│   ├── augmentations.py     # Paper tint, desk surface, perspective warp, shadow, blur, JPEG noise
│   ├── renderers.py         # Ground-truth builder + thermal POS & corporate e-Fatura renderers
│   └── generate.py          # CLI: generate images + JSONL labels
├── src/
│   └── schema.py            # Pydantic schema, prompt, JSON extractor & business-rule validator
├── eval/
│   └── benchmark.py         # Exact-match, numeric tol, line-item F1, math consistency & MD table
├── notebooks/
│   └── colab_train_turkish_receipt_vlm.ipynb  # Self-contained 2-phase Colab training & benchmark
├── api/
│   └── main.py              # FastAPI service (/health, /extract) with guardrail validation
├── demo/
│   └── app.py               # Gradio app ready for Hugging Face Spaces
├── tests/
│   └── test_pipeline.py     # Unit tests for validator, parser, benchmark & generator
├── samples/                 # Generated preview receipts (10 samples + records.jsonl)
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Target JSON Schema

```json
{
  "belge_turu": "market_fisi",
  "satici_adi": "Yıldız Süpermarket Gıda A.Ş.",
  "vkn_tckn": "4829103847",
  "tarih": "2026-11-14",
  "fis_no": "0142",
  "kalemler": [
    {"urun": "TAM YAĞLI SÜT 1L", "adet": 2, "kdv_orani": 1, "tutar": 79.80},
    {"urun": "EKMEK 200G", "adet": 1, "kdv_orani": 1, "tutar": 12.50}
  ],
  "toplam_kdv": 0.91,
  "genel_toplam": 92.30,
  "tutarlilik_dogrulamasi": true
}
```

---

## Sample Synthetic Documents

Generated via `synthetic_generator/generate.py --count 10 --out samples --seed 42 --augment realistic`:

| Market Thermal Receipt | Corporate e-Fatura | Café / Restaurant Slip |
| :---: | :---: | :---: |
| ![Market Receipt](samples/images/tr_doc_0000.jpg) | ![e-Fatura](samples/images/tr_doc_0001.jpg) | ![Restaurant Receipt](samples/images/tr_doc_0002.jpg) |

---

## Before vs. After Benchmark (Held-Out Test Set)

Evaluated on **`50` held-out test documents** (mixed synthetic Turkish thermal receipts / corporate e-Faturas + real `CORD-v2` camera receipts) never seen during training.

- **Base Model:** `unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit`
- **Fine-Tuning:** QLoRA (`r=16`, `lora_alpha=16`, `41.1M` / `3.80B` trainable parameters = `1.08%`), `2` epochs (`658` steps, effective batch size `8`), `adamw_8bit`, `lr=2e-4`
- **Dataset:** `2,850` total (`2,500` synthetic TR + `350` real `CORD-v2`) → `Train: 2,630` | `Val: 120` | `Test: 100`
- **Hardware & Cost:** Single **NVIDIA L4 (22.5 GB VRAM)** on Google Colab (~1 hr training, **`4.83` Compute Units** total including baseline & final eval)
- **Avg Inference Latency (L4 GPU):** Baseline `6,520.9 ms` → Fine-Tuned **`5,689.1 ms`** (`-831.8 ms`)

| Metric | Baseline (`Qwen2.5-VL-3B`) | Fine-Tuned (QLoRA) | Delta |
| :--- | :---: | :---: | :---: |
| Valid JSON Rate (%) | 82.0% | **100.0%** | +18.0 pp |
| Document Type Exact Match (%) | 30.0% | **96.0%** | +66.0 pp |
| VKN / TCKN Exact Match (%) | 61.9% | **100.0%** | +38.1 pp |
| Date Exact Match (%) | 66.7% | **100.0%** | +33.3 pp |
| Grand Total Accuracy (±0.10 TL / ±0.5%) (%) | 74.0% | **100.0%** | +26.0 pp |
| Total KDV Accuracy (±0.10 TL / ±1.0%) (%) | 78.0% | **100.0%** | +22.0 pp |
| Line-Item F1 Score (%) | 71.5% | **100.0%** | +28.5 pp |
| Arithmetic / Rule Consistency (%) | 60.0% | **90.0%** | +30.0 pp |

> **Evaluation Note:** Line-item and field scores were measured on the held-out `synthetic_tr + CORD-v2` split. The `90.0%` arithmetic consistency rate reflects real `CORD-v2` receipts that include unitemized tax/service/discount lines. For real-world production deployment, the next recommended step is benchmarking on an independent golden set of real crumpled Turkish retail POS receipts.

---

## Quickstart

### 1. Generate Synthetic Turkish Receipts & e-Invoices
```bash
pip install -r requirements.txt
python -m synthetic_generator.generate --count 100 --out data/synth --seed 42 --augment mixed
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 3. Train & Benchmark on Google Colab
1. Upload `notebooks/colab_train_turkish_receipt_vlm.ipynb` to Google Colab.
2. **Phase 1 (Free CPU — 0 Compute Units):** Builds 2,500 synthetic Turkish documents + merges real `CORD-v2` receipts (when available) into `train.jsonl`, `val.jsonl`, and held-out `test.jsonl` on Google Drive.
3. **Phase 2 (L4 or A100 GPU):** Runs **Baseline Evaluation**, fine-tunes `unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit` with QLoRA, runs **Fine-Tuned Evaluation** on the exact same test set, and prints the ready-to-paste Markdown table.

### 4. Serve with FastAPI & Docker
```bash
docker build -t turkish-receipt-vlm .
docker run --gpus all -p 8000:8000 -e MODEL_DIR=/app/model/lora_adapter turkish-receipt-vlm
```

### 5. Launch Gradio Demo (Hugging Face Spaces)
```bash
python demo/app.py
```

---

## License
MIT License. Synthetic documents generated by this repository carry no fiscal value and are labeled for educational/ML research purposes only.
