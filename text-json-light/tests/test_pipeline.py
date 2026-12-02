"""Comprehensive unit tests for the SoTA v2 Document-to-JSON pipeline."""

import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from doc2json_pipeline import (
    DOC2JSON_JSON_SCHEMA,
    REQUIRED_TOP_LEVEL_KEYS,
    compute_record_metrics,
    evaluate_batch,
    has_extracted_content,
    normalize_bad_scan,
    normalize_cord_receipt,
    normalize_funsd_form,
    normalize_gnhk_page,
    normalize_handwritten_form,
    normalize_iam_handwritten_note,
    normalize_printed_invoice,
    normalize_table_gridlines,
    reward_arithmetic_consistency,
    reward_extraction_f1,
    reward_json_schema,
    reward_no_column_duplication,
)


class TestDoc2JsonV2Pipeline(unittest.TestCase):
    def test_normalize_printed_invoice_unified_item_keys(self):
        sample = {
            "ground_truth": json.dumps(
                {
                    "gt_parse": {
                        "header": {"invoice_no": "40378170", "seller": "Acme Corp"},
                        "items": [
                            {
                                "item_desc": "Wine Corkscrew Set",
                                "item_qty": "1,00",
                                "item_net_price": "7,50",
                                "item_gross_worth": "8,25",
                            }
                        ],
                        "summary": {"total_gross_worth": "$8,25"},
                    }
                }
            )
        }
        out = normalize_printed_invoice(sample)
        self.assertEqual(set(out.keys()), set(REQUIRED_TOP_LEVEL_KEYS))
        self.assertEqual(out["line_items"][0]["name"], "Wine Corkscrew Set")
        self.assertEqual(out["line_items"][0]["price"], "8,25")

    def test_normalize_cord_receipt(self):
        sample = {
            "ground_truth": json.dumps(
                {
                    "gt_parse": {
                        "menu": [
                            {"nm": "Nasi Campur", "cnt": "1 x", "price": "75,000", "sub": {"nm": "Spicy"}},
                        ],
                        "sub_total": {"subtotal_price": "75,000"},
                        "total": {"total_price": "75,000"},
                    }
                }
            )
        }
        out = normalize_cord_receipt(sample)
        self.assertEqual(out["document_type"], "receipt")
        self.assertEqual(out["line_items"][0]["modifier"], "Spicy")

    def test_normalize_handwritten_and_fax_form(self):
        sample = {
            "doc_type": "patient_intake_form",
            "taxonomy_name": "Patient Intake Form",
            "fields": [
                {"key": "patient_name", "label": "Full Name", "value": "Yusuf Rossi", "handwritten": True},
                {"key": "bad", "label": "Blurry", "value": "???", "legibility": "illegible"},
            ],
            "checkboxes": [{"label": "Sex", "checked": ["Other"]}],
            "signatures": [{"signer": "Yusuf Rossi"}],
            "initials": [{"text": "AK"}],
            "annotations": [{"text": "urgent"}],
        }
        out = normalize_handwritten_form(sample)
        self.assertIn("Full Name", out["fields"])
        self.assertNotIn("Blurry", out["fields"])
        self.assertIn("Initials: AK", out["handwritten_notes"])
        self.assertIn("urgent", out["handwritten_notes"])

    def test_normalize_bad_scan_and_table_gridlines(self):
        bad_scan = {
            "doc_type": "invoice",
            "taxonomy_name": "Invoice",
            "fields": [
                {"label": "Invoice No.", "value": "INV-327795", "handwritten": False},
                {"label": "Approved By", "value": "Sam Lee", "handwritten": True},
            ],
        }
        out_scan = normalize_bad_scan(bad_scan)
        self.assertEqual(out_scan["writing_style"], "mixed")

        tbl = {
            "doc_type": "invoice",
            "taxonomy_name": "Invoice",
            "fields": [{"label": "Invoice No.", "value": "SI-4307"}],
            "table": {
                "rows": [
                    ["Item", "Description", "Qty", "Unit Price", "Amount"],
                    ["DK-8390", "Laptop docking station", "1", "105,34 €", "105,34 €"],
                ]
            },
        }
        out_tbl = normalize_table_gridlines(tbl)
        self.assertEqual(out_tbl["line_items"][0]["item_code"], "DK-8390")
        self.assertEqual(out_tbl["line_items"][0]["name"], "Laptop docking station")
        self.assertEqual(out_tbl["line_items"][0]["price"], "105,34 €")

    def test_normalize_gnhk_page_strips_special_tags(self):
        sample = {"text": "%math%\n1 Buy milk\n2 Call %SC% dentist\n"}
        out = normalize_gnhk_page(sample)
        self.assertEqual(out["document_type"], "handwritten_note")
        self.assertEqual(out["writing_style"], "handwritten")
        self.assertEqual(out["handwritten_notes"], ["1 Buy milk", "2 Call dentist"])

    def test_normalize_funsd_filters_non_answer_links(self):
        sample = {
            "text_output": json.dumps(
                {
                    "form": [
                        {"id": 0, "text": "FORM", "label": "header", "box": [10, 10, 100, 30], "linking": []},
                        {"id": 1, "text": "Details:", "label": "question", "box": [10, 50, 80, 70], "linking": [[1, 2], [1, 3], [1, 4]]},
                        {"id": 2, "text": "Sub-q", "label": "question", "box": [20, 80, 100, 100], "linking": []},
                        {"id": 3, "text": "Second", "label": "answer", "box": [100, 90, 200, 110], "linking": [[1, 3]]},
                        {"id": 4, "text": "First", "label": "answer", "box": [100, 50, 200, 70], "linking": [[1, 4]]},
                    ]
                }
            )
        }
        out = normalize_funsd_form(sample)
        self.assertEqual(out["fields"]["Details"], "First | Second")

    def test_grpo_verifiable_rewards(self):
        good_inv = {
            "document_type": "invoice",
            "writing_style": "printed",
            "title": "Invoice",
            "fields": {"invoice_no": "INV-1", "total_gross_worth": "$30.00"},
            "line_items": [{"name": "A", "price": "$10.00"}, {"name": "B", "price": "$20.00"}],
            "checkboxes": {},
            "signatures": [],
            "handwritten_notes": [],
        }
        bad_math_inv = dict(good_inv, fields={"invoice_no": "INV-1", "total_gross_worth": "$999.00"})
        dup_col_form = {
            "document_type": "scanned_form",
            "writing_style": "mixed",
            "title": "Table",
            "fields": {
                "COL A": "STYLE LIGHT 100S | STYLE MENTHOL 100S | STYLE SLIM 100S",
                "COL B": "STYLE LIGHT 100S | STYLE MENTHOL 100S | STYLE SLIM 100S",
                "COL C": "STYLE LIGHT 100S | STYLE MENTHOL 100S | STYLE SLIM 100S",
            },
            "line_items": [],
            "checkboxes": {},
            "signatures": [],
            "handwritten_notes": [],
        }
        broken_json = '{"document_type": "handwritten_note", "handwritten_notes": ["broken "quote""]}'

        r_schema = reward_json_schema([json.dumps(good_inv), broken_json])
        self.assertEqual(r_schema[0], 1.0)
        self.assertEqual(r_schema[1], -1.0)

        r_f1 = reward_extraction_f1([json.dumps(good_inv), broken_json], [json.dumps(good_inv), json.dumps(good_inv)])
        self.assertEqual(r_f1[0], 2.25)
        self.assertEqual(r_f1[1], 0.0)

        r_math = reward_arithmetic_consistency([json.dumps(good_inv), json.dumps(bad_math_inv)])
        self.assertEqual(r_math[0], 0.4)
        self.assertEqual(r_math[1], -0.15)

        r_dup = reward_no_column_duplication([json.dumps(good_inv), json.dumps(dup_col_form)])
        self.assertEqual(r_dup[0], 0.2)
        self.assertEqual(r_dup[1], -0.8)

    def test_json_schema_structure(self):
        self.assertEqual(set(DOC2JSON_JSON_SCHEMA["required"]), set(REQUIRED_TOP_LEVEL_KEYS))
        self.assertFalse(DOC2JSON_JSON_SCHEMA["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
