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
    evaluate_sroie_zero_shot,
    has_extracted_content,
    normalize_bad_scan,
    normalize_cord_receipt,
    normalize_funsd_form,
    normalize_gnhk_page,
    normalize_handwritten_form,
    normalize_html_table_doc,
    normalize_hyperbots_printed_doc,
    normalize_iam_handwritten_note,
    normalize_printed_invoice,
    normalize_table_gridlines,
    normalize_wildreceipt,
    reward_arithmetic_consistency,
    reward_conciseness_and_line_fidelity,
    reward_exact_numbers,
    reward_extraction_f1,
    reward_json_schema,
    reward_no_column_duplication,
    reward_table_completeness,
    reward_verbatim_preservation,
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

    def test_normalize_wildreceipt(self):
        sample = {
            "ground_truth": json.dumps(
                {
                    "gt_parse": {
                        "Store_name_value": "SHIEKH SHOES LLC",
                        "Store_addr_value": "2039 Westminster mall",
                        "Tel_value": "714-899-4822",
                        "Date_value": "6-19-02",
                        "Prod_list": [
                            {"Prod_item_value": "A FRC1MID", "Prod_quantity_value": "1", "Prod_price_value": "79.97"}
                        ],
                        "Tax_list": [{"Tax_value": "6.20"}],
                        "Total_value": "$ 86.17",
                    }
                }
            )
        }
        out = normalize_wildreceipt(sample)
        self.assertEqual(out["document_type"], "receipt")
        self.assertEqual(out["writing_style"], "printed")
        self.assertEqual(out["title"], "SHIEKH SHOES LLC")
        self.assertEqual(out["fields"]["Tax"], "6.20")
        self.assertEqual(out["fields"]["Total"], "$ 86.17")
        self.assertEqual(len(out["line_items"]), 1)
        self.assertEqual(out["line_items"][0]["name"], "A FRC1MID")
        self.assertEqual(out["line_items"][0]["price"], "79.97")

    def test_normalize_html_table_doc_colspan_and_sections(self):
        html = """
        <table>
          <tr><td>(in millions)</td><td colspan="2">Year Ended</td></tr>
          <tr><td></td><td>2017</td><td>2016</td></tr>
          <tr><td>Operating results:</td><td></td><td></td></tr>
          <tr><td>Revenue</td><td>$1,200</td><td>$1,050</td></tr>
          <tr><td>Net income</td><td>$180</td><td>$(45)</td></tr>
        </table>
        """
        out = normalize_html_table_doc({"html_table": html}, document_type="financial_table")
        self.assertEqual(out["document_type"], "financial_table")
        self.assertEqual(out["title"], "(in millions)")
        self.assertEqual(len(out["line_items"]), 2)
        self.assertEqual(out["line_items"][0]["section"], "Operating results")
        self.assertEqual(out["line_items"][0]["item"], "Revenue")
        self.assertEqual(out["line_items"][0]["Year Ended / 2017"], "$1,200")
        self.assertEqual(out["line_items"][1]["Year Ended / 2016"], "$(45)")

    def test_evaluate_sroie_zero_shot(self):
        gts = [{"company": "ACME MART", "address": "123 MAIN ST", "date": "12/05/2020", "total": "45.50"}]
        pred = json.dumps(
            {
                "document_type": "receipt",
                "writing_style": "printed",
                "title": "ACME MART",
                "fields": {"Store Address": "123 MAIN ST", "Date": "12/05/2020", "Total": "$45.50"},
                "line_items": [{"name": "Coffee", "price": "45.50"}],
                "checkboxes": {},
                "signatures": [],
                "handwritten_notes": [],
            }
        )
        res = evaluate_sroie_zero_shot([pred], gts)
        self.assertEqual(res["strict_json_rate"], 1.0)
        self.assertEqual(res["overall_exact_acc"], 1.0)
        self.assertEqual(res["overall_soft_acc"], 1.0)

    def test_v4_rewards_verbatim_and_conciseness_line_fidelity(self):
        gold_form = {
            "document_type": "scanned_form",
            "writing_style": "mixed",
            "title": "Form",
            "fields": {"ACCT. NO.": "1234", "DEPT. NO.": "56"},
            "line_items": [],
            "checkboxes": {},
            "signatures": [],
            "handwritten_notes": [],
        }
        exact_form = dict(gold_form)
        punct_drop_bloat = dict(
            gold_form,
            fields={"ACCT NO.": "1234", "DEPT NO.": "56", "DATE (4)": "", "DATE (5)": "x", "DATE (6)": "y"},
        )
        rv = reward_verbatim_preservation(
            [json.dumps(exact_form), json.dumps(punct_drop_bloat)],
            [json.dumps(gold_form), json.dumps(gold_form)],
        )
        self.assertAlmostEqual(rv[0], 0.7)
        self.assertLess(rv[1], rv[0])

        rc = reward_conciseness_and_line_fidelity(
            [json.dumps(exact_form), json.dumps(punct_drop_bloat)],
            [json.dumps(gold_form), json.dumps(gold_form)],
        )
        self.assertGreater(rc[0], rc[1])

        gold_hw = {
            "document_type": "handwritten_note",
            "writing_style": "handwritten",
            "title": None,
            "fields": {},
            "line_items": [],
            "checkboxes": {},
            "signatures": [],
            "handwritten_notes": ["Line one", "Line two", "Line three"],
        }
        merged_hw = dict(gold_hw, handwritten_notes=["Line one Line two Line three"])
        rc_hw = reward_conciseness_and_line_fidelity(
            [json.dumps(gold_hw), json.dumps(merged_hw)],
            [json.dumps(gold_hw), json.dumps(gold_hw)],
        )
        self.assertGreater(rc_hw[0], rc_hw[1])

    def test_v5_html_table_rowspan_and_br_fixes(self):
        # Exact reproduction of DOC #76 (rowspan=2 on col 0 + colspan=2 on Kappa without <thead>)
        # and DOC #75 (<br/> inside multi-line TNM cell)
        html = """
        <table>
          <tr>
            <td rowspan="2">Questions with categorical responses</td>
            <td colspan="2">Kappa</td>
          </tr>
          <tr>
            <td>Present study</td>
            <td>King et al. 2001</td>
          </tr>
          <tr>
            <td>Q1. Belief system</td>
            <td>0.73<br/>(0.68-0.78)</td>
            <td>0.79</td>
          </tr>
        </table>
        """
        v5_out = normalize_html_table_doc({"html_table": html}, document_type="scientific_table", legacy_v4=False)
        self.assertEqual(len(v5_out["line_items"]), 1)
        self.assertEqual(v5_out["line_items"][0]["Questions with categorical responses"], "Q1. Belief system")
        self.assertEqual(v5_out["line_items"][0]["Kappa / Present study"], "0.73 (0.68-0.78)")
        self.assertEqual(v5_out["line_items"][0]["Kappa / King et al. 2001"], "0.79")

        leg_out = normalize_html_table_doc({"html_table": html}, document_type="scientific_table", legacy_v4=True)
        self.assertEqual(len(leg_out["line_items"]), 2)

    def test_v5_prepare_image_area_budget_preserves_tall_receipts(self):
        from PIL import Image
        from doc2json_pipeline import prepare_image_v5

        tall_receipt = Image.new("RGB", (750, 2400), (255, 255, 255))
        kept = prepare_image_v5(tall_receipt, max_pixels=2_580_480)
        self.assertEqual(kept.size, (750, 2400))

        huge_scan = Image.new("RGB", (3000, 4000), (255, 255, 255))
        scaled = prepare_image_v5(huge_scan, max_pixels=2_580_480)
        self.assertLessEqual(scaled.size[0] * scaled.size[1], 2_590_000)
        self.assertGreater(scaled.size[0], 1350)

    def test_v5_funsd_plus_blank_masking_and_leak_guard(self):
        from PIL import Image
        from doc2json_pipeline import (
            build_spatial_grounded_view,
            extract_funsd_word_tokens,
            is_leak_free_from_test,
            make_blank_masked_form_view,
            normalize_funsd_plus_form,
        )

        sample = {
            "words": ["FAX", "SHEET", "TO:", "Mark", "Berlind", "DATE:", "July", "24,", "1998", "PAGES:"],
            "bboxes": [
                [100, 10, 140, 30], [145, 10, 200, 30],
                [20, 60, 50, 80], [60, 60, 100, 80], [105, 60, 160, 80],
                [20, 100, 65, 120], [75, 100, 110, 120], [115, 100, 140, 120], [145, 100, 185, 120],
                [20, 140, 80, 160],
            ],
            "labels": [1, 1, 2, 3, 3, 2, 3, 3, 3, 2],
            "grouped_words": [[0, 1], [2], [3, 4], [5], [6, 7, 8], [9]],
            "linked_groups": [[0], [1, 2], [3, 4], [5]],
        }
        target, boxes = normalize_funsd_plus_form(sample)
        self.assertEqual(target["title"], "FAX SHEET")
        self.assertEqual(target["fields"]["TO"], "Mark Berlind")
        self.assertEqual(target["fields"]["DATE"], "July 24, 1998")
        self.assertNotIn("PAGES", target["fields"])

        img = Image.new("RGB", (240, 200), (248, 248, 245))
        masked = make_blank_masked_form_view(img, target, boxes, random.Random(42), erase_fraction=0.5)
        self.assertIsNotNone(masked)
        _, masked_target = masked
        self.assertEqual(len(masked_target["fields"]), 1)

        grounded = build_spatial_grounded_view(img, target, boxes)
        self.assertIsNotNone(grounded)
        _, g_json = grounded
        self.assertIn("TO", g_json["grounded_fields"])
        self.assertEqual(len(g_json["grounded_fields"]["TO"]["bbox_2d"]), 4)

        toks = extract_funsd_word_tokens(sample)
        self.assertFalse(is_leak_free_from_test(toks, [toks]))
        other_toks = extract_funsd_word_tokens(["completely", "different", "purchase", "requisition", "laboratory"])
        self.assertTrue(is_leak_free_from_test(toks, [other_toks]))

    def test_v5_xfund_multilingual_unicode_metrics(self):
        from doc2json_pipeline import normalize_xfund_multilingual_form

        doc = {
            "document": [
                {"id": 0, "label": "header", "text": "申請書", "box": [100, 10, 200, 40], "linking": []},
                {"id": 1, "label": "question", "text": "氏名：", "box": [20, 60, 80, 85], "linking": [[1, 2]]},
                {"id": 2, "label": "answer", "text": "山田 太郎", "box": [90, 60, 180, 85], "linking": [[1, 2]]},
                {"id": 3, "label": "question", "text": "Geschäftsnummer:", "box": [20, 100, 150, 125], "linking": [[3, 4]]},
                {"id": 4, "label": "answer", "text": "München-42", "box": [160, 100, 260, 125], "linking": [[3, 4]]},
            ]
        }
        out = normalize_xfund_multilingual_form(doc, lang="ja")
        self.assertEqual(out["title"], "申請書")
        self.assertEqual(out["fields"]["氏名"], "山田 太郎")
        self.assertEqual(out["fields"]["Geschäftsnummer"], "München-42")

        wrong_cjk = json.loads(json.dumps(out))
        wrong_cjk["fields"]["氏名"] = "佐藤 花子"
        m_exact = compute_record_metrics(out, out)
        m_wrong = compute_record_metrics(wrong_cjk, out)
        self.assertEqual(m_exact["exact_f1"], 1.0)
        self.assertLess(m_wrong["exact_f1"], 1.0)

    def test_v5_custom_schema_mall_receipt_and_sroie_schema(self):
        from doc2json_pipeline import (
            build_custom_schema_view,
            evaluate_custom_schema_sroie,
            normalize_mall_receipt_custom,
        )

        mall_row = {
            "ground_truth": json.dumps(
                {"gt_parse": {"shop_name": "西贝莜面村", "paid_at": "2023-06-26 12:28:13", "order_id": "2306260143"}}
            )
        }
        res = normalize_mall_receipt_custom(mall_row)
        self.assertIsNotNone(res)
        prompt, target = res
        self.assertIn("JSON Template:", prompt)
        self.assertEqual(target["shop_name"], "西贝莜面村")
        self.assertIsNone(target["price"])
        self.assertIsNone(target["paid_type"])

        rec8 = {
            "document_type": "invoice",
            "writing_style": "printed",
            "title": "Invoice",
            "fields": {"Invoice No": "INV-9", "Total": "$50.00"},
            "line_items": [{"name": "Pen", "price": "$25.00"}, {"name": "Book", "price": "$25.00"}],
            "checkboxes": {},
            "signatures": [],
            "handwritten_notes": [],
        }
        cs = build_custom_schema_view(rec8, random.Random(7))
        self.assertIsNotNone(cs)
        _, cs_target = cs
        self.assertTrue(any(v is None for v in cs_target.values()))

        sroie_gt = [{"company": "UNIHAKKA", "address": "12 JALAN TAMPOI", "date": "19/05/2018", "total": "8.50"}]
        sroie_pred = [json.dumps({"company": "UNIHAKKA", "address": "12 JALAN TAMPOI", "date": "19/05/2018", "total": "RM 8.50"})]
        ev = evaluate_custom_schema_sroie(sroie_pred, sroie_gt)
        self.assertEqual(ev["overall_exact_acc"], 1.0)

    def test_v5_multipage_dpo_negatives_and_multigrpo(self):
        from PIL import Image
        from doc2json_pipeline import (
            compose_multipage_stitched_invoice,
            generate_hard_negative_json,
            make_v5_multigrpo_reward_fn,
            reward_olmocr_unit_tests,
        )

        r1 = {
            "image": Image.new("RGB", (600, 800), (255, 255, 255)),
            "target": {
                "document_type": "invoice",
                "writing_style": "printed",
                "title": "Invoice",
                "fields": {"Invoice No": "101"},
                "line_items": [{"name": "Item 1", "price": "10.00"}],
                "checkboxes": {},
                "signatures": [],
                "handwritten_notes": [],
            },
        }
        r2 = {
            "image": Image.new("RGB", (600, 800), (255, 255, 255)),
            "target": {
                "document_type": "invoice",
                "writing_style": "printed",
                "title": "Invoice",
                "fields": {"Total": "30.00"},
                "line_items": [{"name": "Item 2", "price": "20.00"}],
                "checkboxes": {},
                "signatures": ["Jane Doe"],
                "handwritten_notes": [],
            },
        }
        mp = compose_multipage_stitched_invoice(r1, r2)
        self.assertIsNotNone(mp)
        self.assertEqual(len(mp["target"]["line_items"]), 2)
        self.assertEqual(mp["target"]["fields"]["Total"], "30.00")

        neg_str = generate_hard_negative_json(mp["target"], random.Random(123))
        self.assertIsNotNone(neg_str)
        self.assertNotEqual(neg_str, json.dumps(mp["target"], ensure_ascii=False))

        good_s = json.dumps(mp["target"], ensure_ascii=False)
        ut = reward_olmocr_unit_tests([good_s, neg_str], [good_s, good_s])
        self.assertEqual(ut[0], 1.0)
        self.assertLess(ut[1], ut[0])

        mgrpo = make_v5_multigrpo_reward_fn(num_generations=2)
        m_scores = mgrpo([good_s, neg_str], [good_s, good_s])
        self.assertEqual(len(m_scores), 2)
        self.assertGreater(m_scores[0], m_scores[1])


if __name__ == "__main__":
    unittest.main()
