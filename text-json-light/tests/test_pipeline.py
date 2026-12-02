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
    normalize_hyperbots_printed_doc,
    normalize_iam_handwritten_note,
    normalize_printed_invoice,
    normalize_table_gridlines,
    reward_arithmetic_consistency,
    reward_exact_numbers,
    reward_extraction_f1,
    reward_json_schema,
    reward_no_column_duplication,
    reward_table_completeness,
    select_best_of_n_consensus,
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

    def test_normalize_bad_scan_extracts_aligned_tables(self):
        sample = {
            "doc_type": "bank_statement",
            "taxonomy_name": "Bank Statement",
            "fields": [{"label": "Account Holder", "value": "Oliver Garcia", "handwritten": False}],
            "blocks": [
                {
                    "label": "table",
                    "text": (
                        "Date        Description                    Withdrawals  Deposits  Balance\n"
                        "07/22/2025  CARD PAYMENT LAKESHORE 2811    $855.25                $17,912.32\n"
                        "07/25/2025  DIRECT DEPOSIT PAYROLL                      $2,500.00 $20,412.32\n"
                    ),
                }
            ],
        }
        out = normalize_bad_scan(sample)
        self.assertEqual(len(out["line_items"]), 2)
        self.assertEqual(out["line_items"][0]["date"], "07/22/2025")
        self.assertEqual(out["line_items"][0]["withdrawals"], "$855.25")
        self.assertNotIn("deposits", out["line_items"][0])
        self.assertEqual(out["line_items"][0]["balance"], "$17,912.32")
        self.assertEqual(out["line_items"][1]["deposits"], "$2,500.00")
        self.assertEqual(out["line_items"][1]["balance"], "$20,412.32")

        legacy = normalize_bad_scan(sample, include_tables=False)
        self.assertEqual(legacy["line_items"], [])

    def test_normalize_hyperbots_printed_doc_from_ocr_text(self):
        sample = {
            "doc_type": "invoice",
            "taxonomy_name": "Invoice",
            "fields": [{"label": "Invoice No.", "value": "SI-0499"}],
            "ocr_text": (
                "COMMERCIAL INVOICE\n\n"
                "Invoice No.: SI-0499\n\n"
                "Item     Description                 Qty  Unit Price  Amount\n"
                "PP-9249  A4 copy paper, 5-ream case  25   £24.30      £607.50\n"
                "CW-7501  Cleanroom wipes (300)       10   £26.05      £260.50\n\n"
                "Subtotal: £868.00\n"
            ),
        }
        out = normalize_hyperbots_printed_doc(sample)
        self.assertEqual(len(out["line_items"]), 2)
        self.assertEqual(out["line_items"][0]["item_code"], "PP-9249")
        self.assertEqual(out["line_items"][0]["quantity"], "25")
        self.assertEqual(out["line_items"][0]["unit_price"], "£24.30")
        self.assertEqual(out["line_items"][0]["price"], "£607.50")

    def test_v3_rewards_exact_numbers_and_table_completeness(self):
        gold = {
            "document_type": "invoice",
            "writing_style": "printed",
            "title": "Invoice",
            "fields": {"Invoice No.": "INV-41575", "Total": "$4,436.46"},
            "line_items": [
                {"item_code": "A1", "name": "Widget", "quantity": "2", "unit_price": "$10.00", "price": "$20.00"},
                {"item_code": "B2", "name": "Gadget", "quantity": "3", "unit_price": "$15.00", "price": "$45.00"},
            ],
            "checkboxes": {},
            "signatures": [],
            "handwritten_notes": [],
        }
        exact_pred = dict(gold)
        digit_slip = dict(gold, fields={"Invoice No.": "INV-41573", "Total": "$436.46"})
        dropped_tbl = dict(gold, line_items=[])

        r_num = reward_exact_numbers(
            [json.dumps(exact_pred), json.dumps(digit_slip)],
            [json.dumps(gold), json.dumps(gold)],
        )
        self.assertAlmostEqual(r_num[0], 0.8)
        self.assertLess(r_num[1], r_num[0])

        r_tbl = reward_table_completeness(
            [json.dumps(exact_pred), json.dumps(dropped_tbl)],
            [json.dumps(gold), json.dumps(gold)],
        )
        self.assertAlmostEqual(r_tbl[0], 0.6)
        self.assertEqual(r_tbl[1], -0.6)

    def test_select_best_of_n_consensus_fixes_isolated_digit_slip(self):
        good = {
            "document_type": "invoice",
            "writing_style": "printed",
            "title": "Invoice",
            "fields": {"Invoice No.": "INV-41575", "Total": "$20.00"},
            "line_items": [{"name": "Widget", "quantity": "2", "unit_price": "$10.00", "price": "$20.00"}],
            "checkboxes": {},
            "signatures": [],
            "handwritten_notes": [],
        }
        slip = json.loads(json.dumps(good))
        slip["fields"]["Invoice No."] = "INV-41573"
        slip["fields"]["Total"] = "$2.00"

        # Even if greedy candidate #0 had the isolated digit slip, 4/5 consensus recovers INV-41575 & $20.00!
        cands = [json.dumps(slip)] + [json.dumps(good)] * 4
        doc, _, meta = select_best_of_n_consensus(cands)
        self.assertIsNotNone(doc)
        self.assertEqual(doc["fields"]["Invoice No."], "INV-41575")
        self.assertEqual(doc["fields"]["Total"], "$20.00")
        self.assertEqual(meta["n_valid"], 5)


if __name__ == "__main__":
    unittest.main()
