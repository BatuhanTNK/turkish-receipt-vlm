from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Optional

from src.schema import USER_PROMPT, validate_receipt
from synthetic_generator.augmentations import apply_camera_augmentations
from synthetic_generator.catalogs import find_fonts
from synthetic_generator.renderers import generate_document_data, render_document


def generate_dataset(
    count: int,
    out_dir: Path,
    seed: int = 42,
    augment: str = "realistic",
    doc_type: Optional[str] = None,
) -> Path:
    """Generate `count` synthetic Turkish receipts & e-invoices with JSONL labels."""
    rng = random.Random(seed)
    fonts = find_fonts()
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    records_path = out_dir / "records.jsonl"
    type_cycle = ["market_fisi", "e_fatura", "restoran_kafe", "akaryakit_fisi", "eczane_fisi"]

    with open(records_path, "w", encoding="utf-8") as f:
        for i in range(count):
            chosen_type = doc_type if doc_type else (type_cycle[i % len(type_cycle)] if count <= 15 else None)
            gt, meta = generate_document_data(rng, doc_type=chosen_type)

            # Guarantee 100% mathematically consistent synthetic labels
            check = validate_receipt(gt)
            assert check["tutarlilik_dogrulamasi"], f"Generated invalid synthetic doc: {check['uyarilar']}"

            img = render_document(gt, meta, rng, fonts=fonts)
            if augment != "clean":
                level = augment
                if augment == "mixed":
                    level = rng.choices(["clean", "realistic", "hard"], weights=[0.15, 0.60, 0.25], k=1)[0]
                img = apply_camera_augmentations(img, rng, level=level)

            rel_path = f"images/tr_doc_{i:04d}.jpg"
            abs_path = out_dir / rel_path
            img.save(abs_path, format="JPEG", quality=88, optimize=True)

            rec = {
                "image": rel_path,
                "source": "synthetic_tr",
                "belge_turu": gt["belge_turu"],
                "prompt": USER_PROMPT,
                "target": json.dumps(gt, ensure_ascii=False),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Generated {count} synthetic Turkish documents -> {out_dir} (labels: {records_path})")
    return records_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthetic Turkish Thermal Receipt & e-Invoice Generator"
    )
    parser.add_argument("--count", type=int, default=10, help="Number of documents to generate")
    parser.add_argument("--out", type=str, default="samples", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--augment",
        type=str,
        default="realistic",
        choices=["clean", "realistic", "hard", "mixed"],
        help="Camera augmentation difficulty",
    )
    parser.add_argument(
        "--doc-type",
        type=str,
        default=None,
        choices=["market_fisi", "restoran_kafe", "akaryakit_fisi", "eczane_fisi", "e_fatura"],
        help="Optional fixed document type",
    )
    args = parser.parse_args()
    generate_dataset(
        count=args.count,
        out_dir=Path(args.out),
        seed=args.seed,
        augment=args.augment,
        doc_type=args.doc_type,
    )


if __name__ == "__main__":
    main()
