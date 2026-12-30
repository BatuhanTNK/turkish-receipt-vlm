from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from eval.benchmark import evaluate_predictions, format_comparison_markdown
from src.schema import extract_json_block, validate_receipt
from synthetic_generator.generate import generate_dataset
from synthetic_generator.renderers import generate_document_data


class TestTurkishReceiptPipeline(unittest.TestCase):
    def test_validate_receipt_valid(self) -> None:
        doc = {
            "belge_turu": "market_fisi",
            "satici_adi": "Örnek Market A.Ş.",
            "vkn_tckn": "1234567890",
            "tarih": "2026-11-20",
            "fis_no": "0042",
            "kalemler": [
                {"urun": "SÜT 1L", "adet": 2, "kdv_orani": 1, "tutar": 80.0},
                {"urun": "EKMEK", "adet": 1, "kdv_orani": 1, "tutar": 12.5},
            ],
            "toplam_kdv": 0.92,
            "genel_toplam": 92.5,
        }
        res = validate_receipt(doc)
        self.assertTrue(res["tutarlilik_dogrulamasi"], res["uyarilar"])
        self.assertAlmostEqual(res["kalem_toplami"], 92.5, places=2)

    def test_validate_receipt_catches_errors(self) -> None:
        bad = {
            "belge_turu": "market_fisi",
            "satici_adi": "Hatalı Market",
            "vkn_tckn": "12345",  # invalid length
            "tarih": "20-11-2026",  # invalid ISO format
            "fis_no": "1",
            "kalemler": [{"urun": "ELMA", "adet": 1, "kdv_orani": 1, "tutar": 20.0}],
            "toplam_kdv": 50.0,  # >25% of total
            "genel_toplam": 100.0,  # mismatch vs 20.0
        }
        res = validate_receipt(bad)
        self.assertFalse(res["tutarlilik_dogrulamasi"])
        self.assertGreaterEqual(len(res["uyarilar"]), 4)

    def test_extract_json_block_variants(self) -> None:
        raw = '{"genel_toplam": 42.5}'
        fenced = "İşte sonuç:\n```json\n{\"genel_toplam\": 42.5}\n```"
        prose = 'Çıkarılan veri: {"genel_toplam": 42.5} teşekkürler.'
        for txt in (raw, fenced, prose):
            parsed = extract_json_block(txt)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["genel_toplam"], 42.5)
        self.assertIsNone(extract_json_block("not json at all"))

    def test_synthetic_generator_all_types_valid(self) -> None:
        rng = random.Random(123)
        for dtype in ("market_fisi", "restoran_kafe", "akaryakit_fisi", "eczane_fisi", "e_fatura"):
            gt, _ = generate_document_data(rng, doc_type=dtype)
            res = validate_receipt(gt)
            self.assertTrue(res["tutarlilik_dogrulamasi"], f"{dtype}: {res['uyarilar']}")
            self.assertEqual(gt["belge_turu"], dtype)
            self.assertGreater(gt["genel_toplam"], 0)

    def test_generate_dataset_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            records_path = generate_dataset(count=5, out_dir=out_dir, seed=7, augment="realistic")
            self.assertTrue(records_path.exists())
            lines = records_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 5)
            for line in lines:
                rec = json.loads(line)
                img_path = out_dir / rec["image"]
                self.assertTrue(img_path.exists())
                with Image.open(img_path) as im:
                    self.assertGreater(im.width, 300)
                    self.assertGreater(im.height, 300)
                target = json.loads(rec["target"])
                self.assertTrue(validate_receipt(target)["tutarlilik_dogrulamasi"])

    def test_benchmark_metrics_and_markdown(self) -> None:
        gold = {
            "belge_turu": "market_fisi",
            "satici_adi": "Test Market",
            "vkn_tckn": "1234567890",
            "tarih": "2026-10-10",
            "fis_no": "0001",
            "kalemler": [
                {"urun": "TAM YAĞLI SÜT 1L", "adet": 1, "kdv_orani": 1, "tutar": 40.0},
                {"urun": "EKMEK 200G", "adet": 1, "kdv_orani": 1, "tutar": 10.0},
            ],
            "toplam_kdv": 0.50,
            "genel_toplam": 50.0,
        }
        perfect = evaluate_predictions([json.dumps(gold, ensure_ascii=False)], [gold])
        self.assertEqual(perfect["valid_json_rate"], 100.0)
        self.assertEqual(perfect["exact_match_vkn"], 100.0)
        self.assertEqual(perfect["exact_match_tarih"], 100.0)
        self.assertEqual(perfect["genel_toplam_acc"], 100.0)
        self.assertEqual(perfect["line_item_f1"], 100.0)
        self.assertEqual(perfect["math_consistency_rate"], 100.0)

        bad = evaluate_predictions(["invalid output"], [gold])
        self.assertEqual(bad["valid_json_rate"], 0.0)
        self.assertEqual(bad["line_item_f1"], 0.0)

        table = format_comparison_markdown(bad, perfect)
        self.assertIn("Baseline", table)
        self.assertIn("+100.0 pp", table)


if __name__ == "__main__":
    unittest.main()
