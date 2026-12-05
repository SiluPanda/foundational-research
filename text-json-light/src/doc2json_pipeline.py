"""SoTA v2 Printed + Handwritten Document-to-JSON Pipeline.

Covers 9 complementary, ungated Hugging Face document datasets:
  Original 5 (v1 apples-to-apples benchmark):
    1. `katanaml-org/invoices-donut-data-v1`       (printed invoices + line items)
    2. `naver-clova-ix/cord-v2`                    (real photographed receipts + line items)
    3. `hyperbots-inc/synthetic-handwritten-forms` (9 handwritten form types)
    4. `Teklia/IAM-line`                           (writer-disjoint real cursive notes)
    5. `davidle7/funsd-json`                       (real scanned mixed business forms)
  New 4 (v2 real-world camera, fax, scan degradation & complex multi-column tables):
    6. `radhakrishnadeshpande/gnhk-pagelevel`      (real smartphone photos of handwritten pages)
    7. `hyperbots-inc/synthetic-fax-forms`         (fax-degraded handwritten forms w/ checkboxes)
    8. `hyperbots-inc/synthetic-bad-scans`         (noisy, blurred, folded, rotated scans)
    9. `hyperbots-inc/synthetic-table-gridlines`   (multi-column tables w/ gridlines & struck rows)

Also provides:
  - Strict JSON Schema for XGrammar constrained decoding (`DOC2JSON_JSON_SCHEMA`)
  - Photorealistic PIL/NumPy document & camera augmentations (`augment_document_image`)
  - 4 programmatically verifiable GRPO reward functions (JSON/schema, F1, arithmetic, anti-duplication)
  - Exact + OCR-aware Soft Slot F1 evaluation suite
"""

from __future__ import annotations

import io
import json
import math
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

REQUIRED_TOP_LEVEL_KEYS = (
    "document_type",
    "writing_style",
    "title",
    "fields",
    "line_items",
    "checkboxes",
    "signatures",
    "handwritten_notes",
)

DOC2JSON_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "document_type": {"type": "string"},
        "writing_style": {"type": "string", "enum": ["printed", "handwritten", "mixed"]},
        "title": {"type": ["string", "null"]},
        "fields": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
        },
        "checkboxes": {
            "type": "object",
            "additionalProperties": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "signatures": {
            "type": "array",
            "items": {"type": "string"},
        },
        "handwritten_notes": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": list(REQUIRED_TOP_LEVEL_KEYS),
    "additionalProperties": False,
}

EXTRACTION_INSTRUCTION = (
    "You are a specialist document-to-JSON extraction engine for printed, "
    "handwritten, multilingual, and mixed scanned documents.\n"
    "Extract all structured information from this document image and return "
    "ONLY a single valid JSON object (no markdown fences, no commentary) with "
    "these exact top-level keys:\n"
    '- "document_type": string (e.g., "invoice", "receipt", "kyc_form", '
    '"patient_intake_form", "handwritten_note", "scanned_form", "financial_table", "scientific_table")\n'
    '- "writing_style": one of "printed", "handwritten", or "mixed"\n'
    '- "title": string or null (document title / main header)\n'
    '- "fields": object mapping visible filled field labels (or standard invoice/receipt keys) to string values '
    "(omit blank/unfilled form prompts; never pair an empty prompt with an adjacent printed sub-label)\n"
    '- "line_items": list of objects for itemized/table rows using consistent keys '
    '("name", "quantity", "unit_price", "net_worth", "vat", "price", "discount") or exact table column headers when present; [] if none\n'
    '- "checkboxes": object mapping checkbox group label to list of checked options; {} if none\n'
    '- "signatures": list of signer names or labels found; [] if none\n'
    '- "handwritten_notes": list of handwritten lines, notes, or margin annotations transcribed verbatim as written '
    "(preserve writer spelling, abbreviations, and codes); [] if none"
)

INVOICE_ITEM_KEY_MAP = {
    "item_desc": "name",
    "item_qty": "quantity",
    "item_net_price": "unit_price",
    "item_net_worth": "net_worth",
    "item_vat": "vat",
    "item_gross_worth": "price",
}

CORD_ITEM_KEY_MAP = {
    "nm": "name",
    "cnt": "quantity",
    "unitprice": "unit_price",
    "price": "price",
    "discountprice": "discount",
    "vatyn": "vat",
}

TABLE_HEADER_MAP = {
    "item": "item_code",
    "code": "item_code",
    "sku": "item_code",
    "item code": "item_code",
    "description": "name",
    "item description": "name",
    "product": "name",
    "service": "name",
    "particulars": "name",
    "qty": "quantity",
    "quantity": "quantity",
    "unit price": "unit_price",
    "rate": "unit_price",
    "price": "price",
    "amount": "price",
    "total": "price",
    "line total": "price",
    "net": "net_worth",
    "net amount": "net_worth",
    "tax": "vat",
    "vat": "vat",
    "discount": "discount",
    "date": "date",
    "withdrawals": "withdrawals",
    "debit": "withdrawals",
    "deposits": "deposits",
    "credit": "deposits",
    "balance": "balance",
    "ordered": "ordered",
    "quantity ordered": "ordered",
    "delivered": "delivered",
    "quantity delivered": "delivered",
    "category": "category",
    "purpose": "purpose",
    "net wt (kg)": "net_wt_(kg)",
    "net weight kg": "net_wt_(kg)",
    "cartons": "cartons",
    "packages": "packages",
    "gross weight (kg)": "gross_weight_(kg)",
    "gross weight kg": "gross_weight_(kg)",
    "test": "test",
    "result": "result",
    "units": "units",
    "reference range": "reference_range",
    "type": "type",
    "invoice": "invoice_number",
    "invoice no.": "invoice_number",
    "invoice number": "invoice_number",
    "invoice date": "invoice_date",
    "paid": "paid",
}

_KNOWN_TABLE_HEADERS = set(TABLE_HEADER_MAP.keys()) | {
    "item",
    "description",
    "qty",
    "unit price",
    "amount",
    "date",
    "withdrawals",
    "deposits",
    "balance",
    "ordered",
    "delivered",
    "category",
    "purpose",
    "credits",
    "debits",
    "charges",
    "packages",
    "cartons",
    "net wt (kg)",
    "gross wt (kg)",
    "weight",
    "test",
    "result",
    "reference range",
    "type",
    "earnings",
    "deductions",
    "paid",
    "days",
}

_LABEL_LIST_KEY_MAP = {
    "item_code": "item_code",
    "description": "name",
    "name": "name",
    "quantity": "quantity",
    "quantity_ordered": "ordered",
    "quantity_delivered": "delivered",
    "unit_price": "unit_price",
    "total": "price",
    "amount": "price",
    "price": "price",
    "debit": "withdrawals",
    "credit": "deposits",
    "balance": "balance",
    "date": "date",
    "category": "category",
    "purpose": "purpose",
    "discount": "discount",
    "paid": "paid",
    "type": "type",
    "test": "test",
    "result": "result",
    "units": "units",
    "reference_range": "reference_range",
    "packages": "packages",
    "gross_weight_kg": "gross_weight_(kg)",
    "net_weight_kg": "net_wt_(kg)",
    "cartons": "cartons",
    "invoice_number": "invoice_number",
    "invoice_date": "invoice_date",
    "days_outstanding": "days_outstanding",
}


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        parts = [_clean_str(x) for x in val]
        return " ".join(p for p in parts if p).strip()
    if isinstance(val, dict):
        parts = [_clean_str(v) for v in val.values()]
        return " ".join(p for p in parts if p).strip()
    return re.sub(r"\s+", " ", str(val)).strip()


def _clean_key(key: str) -> str:
    return _clean_str(key).rstrip(":").strip()


def _clean_iam_text(text: str) -> str:
    s = _clean_str(text)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    s = re.sub(r"\s+'(s|t|re|ve|ll|d|m)\b", r"'\1", s)
    return s


def empty_schema(
    document_type: str,
    writing_style: str,
    title: str | None = None,
) -> dict[str, Any]:
    return {
        "document_type": document_type,
        "writing_style": writing_style,
        "title": title,
        "fields": {},
        "line_items": [],
        "checkboxes": {},
        "signatures": [],
        "handwritten_notes": [],
    }


def has_extracted_content(record: dict[str, Any]) -> bool:
    return bool(
        record.get("fields")
        or record.get("line_items")
        or record.get("checkboxes")
        or record.get("signatures")
        or record.get("handwritten_notes")
    )


# ---------------------------------------------------------------------------
# Normalizers (All 9 Datasets)
# ---------------------------------------------------------------------------
def normalize_printed_invoice(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize a row from `katanaml-org/invoices-donut-data-v1`."""
    gt_raw = sample["ground_truth"]
    gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
    parsed = gt.get("gt_parse", gt)
    if (
        isinstance(parsed, dict)
        and list(parsed.keys()) == ["None"]
        and isinstance(parsed["None"], dict)
    ):
        parsed = parsed["None"]

    out = empty_schema(document_type="invoice", writing_style="printed", title="Invoice")
    if not isinstance(parsed, dict):
        return out

    def _map_item(item_dict: dict[str, Any]) -> dict[str, str]:
        mapped: dict[str, str] = {}
        for k, v in item_dict.items():
            v_str = _clean_str(v)
            if not v_str:
                continue
            ck = _clean_key(k)
            mapped[INVOICE_ITEM_KEY_MAP.get(ck, ck)] = v_str
        return mapped

    has_nested = any(k in parsed for k in ("header", "items", "summary"))
    if has_nested:
        for section in ("header", "summary"):
            sec_data = parsed.get(section) or {}
            if isinstance(sec_data, dict):
                for k, v in sec_data.items():
                    v_str = _clean_str(v)
                    if v_str:
                        out["fields"][_clean_key(k)] = v_str

        items = parsed.get("items") or []
        if isinstance(items, dict):
            items = [items]
        for item in items:
            if isinstance(item, dict):
                cleaned = _map_item(item)
                if cleaned:
                    out["line_items"].append(cleaned)
    else:
        flat_item: dict[str, Any] = {}
        for k, v in parsed.items():
            if isinstance(v, (dict, list)):
                continue
            v_str = _clean_str(v)
            if not v_str:
                continue
            ck = _clean_key(k)
            if ck.startswith("item_"):
                flat_item[ck] = v_str
            else:
                out["fields"][ck] = v_str
        if flat_item:
            out["line_items"].append(_map_item(flat_item))

    return out


def normalize_cord_receipt(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize a real photographed receipt from `naver-clova-ix/cord-v2`."""
    gt_raw = sample["ground_truth"]
    gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
    parsed = gt.get("gt_parse", gt)

    out = empty_schema(document_type="receipt", writing_style="printed", title="Receipt")
    if not isinstance(parsed, dict):
        return out

    menu = parsed.get("menu") or []
    if isinstance(menu, dict):
        menu = [menu]
    for entry in menu:
        if not isinstance(entry, dict):
            continue
        row: dict[str, str] = {}
        for k, v in entry.items():
            if k == "sub":
                sub_txt = _clean_str(v)
                if sub_txt:
                    row["modifier"] = sub_txt
                continue
            v_str = _clean_str(v)
            if not v_str:
                continue
            ck = _clean_key(k)
            if ck in CORD_ITEM_KEY_MAP:
                row[CORD_ITEM_KEY_MAP[ck]] = v_str
        if row:
            out["line_items"].append(row)

    for section in ("sub_total", "total"):
        sec = parsed.get(section)
        if isinstance(sec, list):
            merged: dict[str, Any] = {}
            for item in sec:
                if isinstance(item, dict):
                    merged.update(item)
            sec = merged
        if isinstance(sec, dict):
            for k, v in sec.items():
                v_str = _clean_str(v)
                if v_str:
                    out["fields"][_clean_key(k)] = v_str

    return out


def normalize_handwritten_form(
    sample: dict[str, Any],
    default_style: str = "handwritten",
) -> dict[str, Any]:
    """Normalize `hyperbots-inc/synthetic-handwritten-forms` and `synthetic-fax-forms`."""
    doc_type = _clean_str(sample.get("doc_type")) or "handwritten_form"
    title = _clean_str(sample.get("taxonomy_name")) or doc_type.replace("_", " ").title()

    out = empty_schema(document_type=doc_type, writing_style=default_style, title=title)

    checkbox_labels_lower: set[str] = set()
    for cb in sample.get("checkboxes") or []:
        if not isinstance(cb, dict):
            continue
        label = _clean_key(cb.get("label", ""))
        checked = [_clean_str(c) for c in (cb.get("checked") or []) if _clean_str(c)]
        if label:
            out["checkboxes"][label] = checked
            checkbox_labels_lower.add(label.lower())

    fields_list = sample.get("fields") or []
    if fields_list:
        seen_keys: Counter[str] = Counter()
        for f in fields_list:
            if not isinstance(f, dict):
                continue
            # Skip explicitly marked illegible fields in degraded scans
            if f.get("legibility") == "illegible":
                continue
            raw_label = _clean_key(f.get("label") or f.get("key") or "")
            val = _clean_str(f.get("value"))
            if raw_label and val:
                seen_keys[raw_label] += 1
                key_name = (
                    raw_label
                    if seen_keys[raw_label] == 1
                    else f"{raw_label} ({seen_keys[raw_label]})"
                )
                out["fields"][key_name] = val
    elif sample.get("labels"):
        labels = sample["labels"]
        if isinstance(labels, str):
            labels = json.loads(labels)
        if isinstance(labels, dict):
            for k, v in labels.items():
                val = _clean_str(v)
                pretty_k = _clean_key(k).replace("_", " ").title()
                if pretty_k and val and pretty_k.lower() not in checkbox_labels_lower:
                    out["fields"][pretty_k] = val

    for sig in sample.get("signatures") or []:
        if isinstance(sig, dict):
            signer = _clean_str(sig.get("signer") or sig.get("label"))
            if signer:
                out["signatures"].append(signer)

    for ann in sample.get("annotations") or []:
        if isinstance(ann, dict):
            txt = _clean_str(ann.get("text"))
            if txt:
                out["handwritten_notes"].append(txt)

    # Fax forms also include handwritten initials!
    for ini in sample.get("initials") or []:
        if isinstance(ini, dict):
            txt = _clean_str(ini.get("text"))
            if txt and txt not in out["signatures"]:
                out["handwritten_notes"].append(f"Initials: {txt}")

    return out


def _map_table_header(raw_header: str, idx: int) -> str:
    h = _clean_key(raw_header)
    hl = h.lower()
    return TABLE_HEADER_MAP.get(hl, hl.replace(" ", "_")) or f"col_{idx}"


def _extract_aligned_table_from_text(text: str) -> list[dict[str, str]]:
    """Parse fixed-width column-aligned table(s) from Hyperbots blocks or ocr_text.

    Preserves exact printed values (currency symbols, dates, decimals) and handles
    sparse empty cells (such as blank Deposits/Withdrawals columns in bank statements).
    """
    if not text:
        return []

    lines = [ln.rstrip() for ln in str(text).splitlines()]
    items: list[dict[str, str]] = []
    n = len(lines)
    i = 0

    stop_prefixes = (
        "subtotal",
        "sub-total",
        "total",
        "grand total",
        "amount due",
        "balance due",
        "vat",
        "tax",
        "gst",
        "discount",
        "deposit",
        "paid",
        "notes",
        "conditions",
        "terms",
        "payment",
        "remit",
        "thank you",
        "authorized",
        "signature",
        "page ",
    )

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or ":" in stripped:
            i += 1
            continue

        # Find column spans separated by 2+ spaces
        col_matches = list(re.finditer(r"\S+(?: \S+)*", line))
        if len(col_matches) < 2:
            i += 1
            continue

        # Verify at least 2 columns are separated by >= 2 spaces and match known headers
        has_wide_gap = any(
            col_matches[k + 1].start() - col_matches[k].end() >= 2
            for k in range(len(col_matches) - 1)
        )
        if not has_wide_gap:
            i += 1
            continue

        raw_headers = [m.group(0).strip() for m in col_matches]
        known_hits = sum(1 for h in raw_headers if h.lower() in _KNOWN_TABLE_HEADERS)
        if known_hits < 2:
            i += 1
            continue

        # Compute column slice boundaries from header starts
        starts = [m.start() for m in col_matches]
        mapped_headers = [_map_table_header(h, idx) for idx, h in enumerate(raw_headers)]
        col_bounds: list[tuple[int, int | None]] = []
        for idx, st in enumerate(starts):
            # Allow 1-char tolerance on the left when right-aligned values start 1 char early
            lo = 0 if idx == 0 else max(0, st - 1)
            hi = None if idx + 1 == len(starts) else max(lo, starts[idx + 1] - 1)
            col_bounds.append((lo, hi))

        i += 1
        while i < n:
            row_line = lines[i]
            row_stripped = row_line.strip()
            if not row_stripped:
                break
            low = row_stripped.lower()
            if any(low.startswith(p + ":") for p in stop_prefixes):
                break
            if re.match(r"^(subtotal|sub-total|grand total|amount due|balance due)\b", low):
                break
            if re.match(r"^(total|vat|tax|gst|discount)\s*[:$\u20ac\u00a3\u20b9\d(]", low):
                break
            # Skip ASCII divider lines (---, ===)
            if re.fullmatch(r"[-=_|+ ]+", row_stripped):
                i += 1
                continue
            # Check if a second table header begins right here
            sub_matches = list(re.finditer(r"\S+(?: \S+)*", row_line))
            if len(sub_matches) >= 2 and sum(1 for m in sub_matches if m.group(0).strip().lower() in _KNOWN_TABLE_HEADERS) >= 2:
                break

            row_obj: dict[str, str] = {}
            for col_name, (lo, hi) in zip(mapped_headers, col_bounds):
                cell = row_line[lo:hi] if hi is not None else row_line[lo:]
                val = _clean_str(cell)
                if col_name and val:
                    row_obj[col_name] = val
            # Valid data rows must populate at least 2 columns
            if len(row_obj) >= 2:
                items.append(row_obj)
            else:
                break
            i += 1

    return items


def _extract_hyperbots_line_items(sample: dict[str, Any]) -> list[dict[str, str]]:
    """Extract normalized table rows consistently across all Hyperbots document datasets."""
    # 1. Explicit structured `table.rows` (e.g., synthetic-table-gridlines)
    table = sample.get("table") or {}
    rows = table.get("rows") if isinstance(table, dict) else None
    if isinstance(rows, list) and len(rows) >= 2:
        mapped_headers = [_map_table_header(h, idx) for idx, h in enumerate(rows[0])]
        out_items: list[dict[str, str]] = []
        for data_row in rows[1:]:
            if not isinstance(data_row, list):
                continue
            item: dict[str, str] = {}
            for col_name, cell in zip(mapped_headers, data_row):
                val = _clean_str(cell)
                if col_name and val:
                    item[col_name] = val
            if item:
                out_items.append(item)
        if out_items:
            return out_items

    # 2. Explicit table block(s) in `blocks` (e.g., synthetic-bad-scans)
    blocks = sample.get("blocks") or []
    if isinstance(blocks, list):
        block_items: list[dict[str, str]] = []
        for blk in blocks:
            if isinstance(blk, dict) and "table" in str(blk.get("label", "")).lower():
                block_items.extend(_extract_aligned_table_from_text(blk.get("text") or ""))
        if block_items:
            return block_items

    # 3. Aligned table block in `ocr_text` (stamped, fine-print, rotated, invoice-totals)
    ocr_text = sample.get("ocr_text") or ""
    if ocr_text:
        ocr_items = _extract_aligned_table_from_text(ocr_text)
        if ocr_items:
            return ocr_items

    # 4. Fallback: structured list(s) inside `labels` JSON
    labels = sample.get("labels")
    if isinstance(labels, str):
        try:
            labels = json.loads(labels)
        except json.JSONDecodeError:
            labels = None
    if isinstance(labels, dict):
        fallback_items: list[dict[str, str]] = []
        list_keys = (
            "line_items",
            "transactions",
            "items",
            "expenses",
            "results",
            "earnings",
            "deductions",
            "invoices_paid",
            "open_items",
        )
        for lk in list_keys:
            entries = labels.get(lk)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                item = {}
                for k, v in entry.items():
                    val = _clean_str(v)
                    if not val:
                        continue
                    mapped_k = _LABEL_LIST_KEY_MAP.get(k.lower(), k.lower())
                    item[mapped_k] = val
                if item:
                    fallback_items.append(item)
        if fallback_items:
            return fallback_items

    return []


def normalize_bad_scan(sample: dict[str, Any], include_tables: bool = True) -> dict[str, Any]:
    """Normalize `hyperbots-inc/synthetic-bad-scans` (degraded printed/mixed scans + tables)."""
    fields_list = sample.get("fields") or []
    any_hw = any(isinstance(f, dict) and f.get("handwritten") for f in fields_list)
    any_pr = any(isinstance(f, dict) and not f.get("handwritten") for f in fields_list)
    style = "mixed" if (any_hw and any_pr) else ("handwritten" if any_hw else "printed")
    out = normalize_handwritten_form(sample, default_style=style)
    if include_tables:
        out["line_items"] = _extract_hyperbots_line_items(sample)
    return out


def normalize_hyperbots_printed_doc(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize Hyperbots printed/degraded datasets (stamped, fine-print, rotated, invoice-totals)."""
    fields_list = sample.get("fields") or []
    any_hw = any(isinstance(f, dict) and f.get("handwritten") for f in fields_list)
    any_pr = any(isinstance(f, dict) and not f.get("handwritten") for f in fields_list)
    style = "mixed" if (any_hw and any_pr) else ("handwritten" if any_hw else "printed")
    out = normalize_handwritten_form(sample, default_style=style)
    out["line_items"] = _extract_hyperbots_line_items(sample)
    return out


def normalize_table_gridlines(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize `hyperbots-inc/synthetic-table-gridlines` (multi-column tables + fields)."""
    out = normalize_handwritten_form(sample, default_style="printed")
    out["line_items"] = _extract_hyperbots_line_items(sample)
    return out


def normalize_iam_handwritten_note(lines: list[str]) -> dict[str, Any]:
    """Build target JSON for a composed multi-line real human handwritten note (IAM-line)."""
    cleaned_lines = [_clean_iam_text(t) for t in lines if _clean_iam_text(t)]
    out = empty_schema(
        document_type="handwritten_note",
        writing_style="handwritten",
        title=None,
    )
    out["handwritten_notes"] = cleaned_lines
    return out


def normalize_gnhk_page(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize a real smartphone-photographed handwritten page from `gnhk-pagelevel`."""
    raw_text = sample.get("text") or ""
    lines = []
    for raw_line in str(raw_text).splitlines():
        line = _clean_str(raw_line)
        # Skip GNHK placeholder tokens if a line is exclusively a special tag
        if not line or re.fullmatch(r"%[A-Za-z0-9_]+%", line):
            continue
        # Remove inline GNHK placeholder markers like %math% or %SC%
        line = re.sub(r"%[A-Za-z0-9_]+%", "", line).strip()
        line = re.sub(r"\s+", " ", line)
        if line:
            lines.append(line)

    out = empty_schema(
        document_type="handwritten_note",
        writing_style="handwritten",
        title=None,
    )
    out["handwritten_notes"] = lines
    return out


def normalize_funsd_form(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize a row from `davidle7/funsd-json` (strict question->answer in reading order)."""
    raw = sample["text_output"]
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    form = parsed.get("form") or []

    by_id = {
        item["id"]: item
        for item in form
        if isinstance(item, dict) and "id" in item
    }

    def _box_sort_key(item: dict[str, Any]) -> tuple[int, int]:
        box = item.get("box") or [0, 0, 0, 0]
        if isinstance(box, (list, tuple)) and len(box) >= 2:
            return (int(box[1]) // 12, int(box[0]))
        return (0, 0)

    headers = sorted(
        [
            item
            for item in form
            if isinstance(item, dict)
            and item.get("label") == "header"
            and _clean_str(item.get("text"))
        ],
        key=_box_sort_key,
    )
    title = _clean_str(headers[0]["text"]) if headers else "Scanned Form"
    out = empty_schema(document_type="scanned_form", writing_style="mixed", title=title)

    questions = sorted(
        [
            item
            for item in form
            if isinstance(item, dict) and item.get("label") == "question"
        ],
        key=_box_sort_key,
    )

    seen_keys: Counter[str] = Counter()
    for item in questions:
        q_text = _clean_key(item.get("text", ""))
        if not q_text:
            continue
        answer_nodes: list[dict[str, Any]] = []
        seen_dst: set[Any] = set()
        for link in item.get("linking") or []:
            if not (isinstance(link, (list, tuple)) and len(link) == 2):
                continue
            src_id, dst_id = link
            if src_id != item["id"] or dst_id in seen_dst or dst_id not in by_id:
                continue
            target_node = by_id[dst_id]
            if target_node.get("label") != "answer":
                continue
            if _clean_str(target_node.get("text")):
                seen_dst.add(dst_id)
                answer_nodes.append(target_node)

        if answer_nodes:
            answer_nodes.sort(key=_box_sort_key)
            ans_text = " | ".join(_clean_str(n["text"]) for n in answer_nodes)
            seen_keys[q_text] += 1
            key_name = q_text if seen_keys[q_text] == 1 else f"{q_text} ({seen_keys[q_text]})"
            out["fields"][key_name] = ans_text

    return out


# ---------------------------------------------------------------------------
# v4 Real-World OOD Normalizers: WildReceipt, FinTabNet & PubTabNet HTML Tables
# ---------------------------------------------------------------------------
def normalize_wildreceipt(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize a row from `podbilabs/wildreceipt-donut` (real wild photographed receipts).

    Maps into the exact same unified 8-key schema & line-item vocabulary (`name`, `quantity`,
    `price`) as `cord-v2` and `invoices-donut-data-v1` with zero label conflict.
    """
    raw = sample.get("ground_truth") or sample.get("gt_parse") or {}
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    gt = parsed.get("gt_parse", parsed) if isinstance(parsed, dict) else {}

    store_name = _clean_str(gt.get("Store_name_value"))
    out = empty_schema(
        document_type="receipt",
        writing_style="printed",
        title=store_name or "Receipt",
    )

    field_map = [
        ("Store_name_value", "Store Name"),
        ("Store_addr_value", "Store Address"),
        ("Tel_value", "Phone"),
        ("Date_value", "Date"),
        ("Time_value", "Time"),
        ("Subtotal_value", "Subtotal"),
        ("Total_value", "Total"),
    ]
    for src_k, dst_k in field_map:
        val = _clean_str(gt.get(src_k))
        if val:
            out["fields"][dst_k] = val

    # Handle Tax_list (list of {"Tax_value": ...} or strings)
    tax_list = gt.get("Tax_list") or []
    if isinstance(tax_list, list):
        taxes = []
        for entry in tax_list:
            tval = _clean_str(entry.get("Tax_value") if isinstance(entry, dict) else entry)
            if tval:
                taxes.append(tval)
        if len(taxes) == 1:
            out["fields"]["Tax"] = taxes[0]
        elif len(taxes) > 1:
            for idx, tv in enumerate(taxes, start=1):
                out["fields"][f"Tax ({idx})"] = tv

    # Handle Prod_list -> unified line_items vocabulary
    prod_list = gt.get("Prod_list") or []
    if isinstance(prod_list, list):
        for entry in prod_list:
            if not isinstance(entry, dict):
                continue
            item: dict[str, str] = {}
            nm = _clean_str(entry.get("Prod_item_value"))
            qty = _clean_str(entry.get("Prod_quantity_value"))
            pr = _clean_str(entry.get("Prod_price_value"))
            if nm:
                item["name"] = nm
            if qty:
                item["quantity"] = qty
            if pr:
                item["price"] = pr
            if item:
                out["line_items"].append(item)

    return out


def _parse_html_table_to_grid(
    html_str: str,
    preserve_block_spaces: bool = True,
) -> tuple[list[list[str]], int, int]:
    """Parse an HTML `<table>` into a rectangular 2D grid, expanding colspan/rowspan cleanly.

    Returns `(grid, n_thead_rows, span_hdr_rows)` where:
      - `n_thead_rows` is the number of explicit `<thead>` rows (0 if none),
      - `span_hdr_rows` is the multi-row header depth implied by `colspan > 1` or `rowspan > 1`
        in row 0 (fixing non-`<thead>` scientific/financial multi-row headers such as PubTabNet).
    """
    from html.parser import HTMLParser

    block_break_tags = {"br", "p", "div", "li", "tr"}

    class _TableParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.in_table = False
            self.in_thead = False
            self.in_cell = False
            self.cell_buf: list[str] = []
            self.cell_colspan = 1
            self.cell_rowspan = 1
            self.cur_row: list[tuple[str, int, int]] = []
            self.rows: list[tuple[bool, list[tuple[str, int, int]]]] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            t = tag.lower()
            if t == "table" and not self.in_table:
                self.in_table = True
            elif not self.in_table:
                return
            elif t == "thead":
                self.in_thead = True
            elif t == "tr":
                self.cur_row = []
            elif t in ("td", "th"):
                self.in_cell = True
                self.cell_buf = []
                attr_d = dict(attrs)
                try:
                    self.cell_colspan = max(1, min(20, int(attr_d.get("colspan") or 1)))
                except (TypeError, ValueError):
                    self.cell_colspan = 1
                try:
                    self.cell_rowspan = max(1, min(20, int(attr_d.get("rowspan") or 1)))
                except (TypeError, ValueError):
                    self.cell_rowspan = 1
            elif preserve_block_spaces and self.in_cell and t in block_break_tags:
                self.cell_buf.append(" ")

        def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            t = tag.lower()
            if preserve_block_spaces and self.in_table and self.in_cell and t == "br":
                self.cell_buf.append(" ")
            else:
                super().handle_startendtag(tag, attrs)

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if not self.in_table:
                return
            if t == "table":
                self.in_table = False
            elif t == "thead":
                self.in_thead = False
            elif t in ("td", "th") and self.in_cell:
                txt = re.sub(r"\s+", " ", "".join(self.cell_buf)).strip()
                self.cur_row.append((txt, self.cell_colspan, self.cell_rowspan))
                self.in_cell = False
                self.cell_buf = []
            elif preserve_block_spaces and self.in_cell and t in ("p", "div", "li"):
                self.cell_buf.append(" ")
            elif t == "tr" and self.cur_row:
                self.rows.append((self.in_thead, self.cur_row))
                self.cur_row = []

        def handle_data(self, data: str) -> None:
            if self.in_cell:
                self.cell_buf.append(data)

    parser = _TableParser()
    parser.feed(html_str or "")
    if not parser.rows:
        return [], 0, 0

    grid: list[list[str]] = []
    pending_spans: dict[tuple[int, int], str] = {}
    n_thead = 0

    # Detect multi-row header depth from explicit colspan/rowspan structure in row 0
    r0_cells = parser.rows[0][1]
    r0_has_colspan = any(cs > 1 and txt for txt, cs, _ in r0_cells)
    r0_max_rowspan = max((rs for _, _, rs in r0_cells), default=1)
    span_hdr_rows = 0
    if len(parser.rows) >= 3 and (r0_has_colspan or r0_max_rowspan >= 2):
        if r0_max_rowspan >= 2 and r0_has_colspan:
            span_hdr_rows = min(r0_max_rowspan, 3, len(parser.rows) - 1)
        elif r0_has_colspan:
            span_hdr_rows = 2

    for r_idx, (is_th, raw_cells) in enumerate(parser.rows):
        if is_th:
            n_thead = r_idx + 1
        row_out: list[str] = []
        c_idx = 0
        for txt, cspan, rspan in raw_cells:
            while (r_idx, c_idx) in pending_spans:
                row_out.append(pending_spans.pop((r_idx, c_idx)))
                c_idx += 1
            for dc in range(cspan):
                row_out.append(txt)
                for dr in range(1, rspan):
                    pending_spans[(r_idx + dr, c_idx + dc)] = txt
            c_idx += cspan
        while (r_idx, c_idx) in pending_spans:
            row_out.append(pending_spans.pop((r_idx, c_idx)))
            c_idx += 1
        grid.append(row_out)

    max_cols = max((len(r) for r in grid), default=0)
    for r in grid:
        if len(r) < max_cols:
            r.extend([""] * (max_cols - len(r)))
    return grid, n_thead, span_hdr_rows


def normalize_html_table_doc(
    sample: dict[str, Any],
    document_type: str = "financial_table",
    legacy_v4: bool = False,
) -> dict[str, Any]:
    """Normalize `apoidea/fintabnet-html` or `apoidea/pubtabnet-html` into the 8-key schema.

    When `legacy_v4=False` (v5 default), fixes both non-`<thead>` `rowspan=2`/`colspan>1`
    2-row headers and `<br>`/`<p>` block spacing inside multi-line cells.
    """
    html_str = sample.get("html_table") or sample.get("html") or ""
    grid, n_thead, span_hdr_rows = _parse_html_table_to_grid(
        html_str, preserve_block_spaces=not legacy_v4
    )
    out = empty_schema(
        document_type=document_type,
        writing_style="printed",
        title=None,
    )
    if len(grid) < 2:
        return out

    # Determine header rows: explicit <thead>, structural colspan/rowspan header depth, or 2-row banner
    if n_thead > 0 and n_thead < len(grid):
        hdr_rows = grid[:n_thead]
        body_rows = grid[n_thead:]
    elif not legacy_v4 and span_hdr_rows >= 2 and span_hdr_rows < len(grid):
        # Verify row 1 is not purely numeric body values unless col 0 explicitly spanned across rows
        row1 = grid[1]
        r1_val_cells = [c for c in row1[1:] if c]
        r1_looks_pure_data = bool(r1_val_cells) and all(
            re.fullmatch(r"[\$€£¥]?\(?[-+]?[\d,]+\.\d+\)?%?", c.strip())
            for c in r1_val_cells
        )
        if not r1_looks_pure_data:
            hdr_rows = grid[:span_hdr_rows]
            body_rows = grid[span_hdr_rows:]
        else:
            hdr_rows = grid[:1]
            body_rows = grid[1:]
    else:
        row0 = grid[0]
        row1 = grid[1]
        non_empty_r0 = [c for c in row0[1:] if c]
        r0_c0_is_stub = (
            not row0[0]
            or row0[0].startswith("(")
            or "million" in row0[0].lower()
            or "thousand" in row0[0].lower()
        )
        is_two_row_hdr = (
            len(grid) >= 3
            and r0_c0_is_stub
            and not row1[0]
            and len(non_empty_r0) >= 2
            and len(set(non_empty_r0)) < len(non_empty_r0)
            and any(c for c in row1[1:])
            and not any(re.search(r"^\$?\(?[\d,]+\.\d+", c) for c in row1[1:] if c)
        )
        if is_two_row_hdr:
            hdr_rows = grid[:2]
            body_rows = grid[2:]
        else:
            hdr_rows = grid[:1]
            body_rows = grid[1:]

    # Capture optional table unit note in top-left corner cell (e.g. "(in millions)") as title
    top_left = " ".join(r[0] for r in hdr_rows if r and r[0]).strip()
    if top_left and (top_left.startswith("(") or "million" in top_left.lower() or "thousand" in top_left.lower()):
        out["title"] = top_left

    n_cols = len(grid[0])
    col_names: list[str] = []
    seen_cols: Counter[str] = Counter()
    for c in range(n_cols):
        parts: list[str] = []
        for hr in hdr_rows:
            cell = hr[c].strip()
            if cell and (not parts or parts[-1] != cell):
                parts.append(cell)
        if c == 0 and (not parts or parts[0] == out["title"]):
            cname = "item"
        elif parts:
            cname = " / ".join(parts)
        else:
            cname = f"col_{c + 1}"
        seen_cols[cname] += 1
        col_names.append(cname if seen_cols[cname] == 1 else f"{cname} ({seen_cols[cname]})")

    cur_section = ""
    for row in body_rows:
        non_empty = [(i, cell.strip()) for i, cell in enumerate(row) if cell.strip()]
        if not non_empty:
            continue
        # Sub-header section row (only col 0 populated, ends with ":" or all value cols empty)
        if len(non_empty) == 1 and non_empty[0][0] == 0:
            cur_section = non_empty[0][1].rstrip(":").strip()
            continue
        item_dict: dict[str, str] = {}
        for i, cell in non_empty:
            val = cell
            if i == 0 and cur_section and cur_section.lower() not in val.lower():
                item_dict["section"] = cur_section
            item_dict[col_names[i]] = val
        if item_dict:
            out["line_items"].append(item_dict)

    return out


def evaluate_sroie_zero_shot(
    preds_raw: list[str],
    sroie_gts: list[dict[str, str]],
) -> dict[str, Any]:
    """Zero-shot OOD receipt evaluator on `podbilabs/sroie-donut` (`company`, `address`, `date`, `total`).

    Matches each SROIE ground-truth value against all extracted text values (`title` + `fields`
    values) in our unified 8-key JSON output — never requiring SROIE-specific schema memorization.
    """
    field_names = ("company", "address", "date", "total")
    exact_hits = {k: 0 for k in field_names}
    soft_sums = {k: 0.0 for k in field_names}
    counts = {k: 0 for k in field_names}
    strict_ok = 0

    for raw, gt in zip(preds_raw, sroie_gts):
        is_strict, parsed = parse_json_output(raw)
        if is_strict and parsed is not None:
            strict_ok += 1
        cand_vals: list[str] = []
        if isinstance(parsed, dict):
            if parsed.get("title"):
                cand_vals.append(str(parsed["title"]))
            if isinstance(parsed.get("fields"), dict):
                cand_vals.extend(str(v) for v in parsed["fields"].values() if v)
            # Also allow composite address/store candidates by joining Store Name / Store Address
            if isinstance(parsed.get("handwritten_notes"), list):
                cand_vals.extend(str(v) for v in parsed["handwritten_notes"] if v)
        norm_cands = [_norm_token(c) for c in cand_vals if _norm_token(c)]
        num_cands = [re.sub(r"[^0-9.]", "", c) for c in cand_vals if re.search(r"\d", c)]

        for k in field_names:
            g_val = _clean_str(gt.get(k))
            if not g_val:
                continue
            counts[k] += 1
            g_norm = _norm_token(g_val)
            best_sim = 0.0
            is_exact = False
            if k == "total":
                g_num = re.sub(r"[^0-9.]", "", g_val)
                for nc in num_cands:
                    if nc == g_num or (g_num and nc.lstrip("0") == g_num.lstrip("0")):
                        is_exact = True
                        best_sim = 1.0
                        break
                    best_sim = max(best_sim, SequenceMatcher(None, g_num, nc).ratio())
            else:
                for nc in norm_cands:
                    if nc == g_norm:
                        is_exact = True
                        best_sim = 1.0
                        break
                    sim = SequenceMatcher(None, g_norm, nc).ratio()
                    # Also handle substring containment for company/address when model adds extra branch info
                    if g_norm in nc and len(g_norm) >= 6:
                        sim = max(sim, len(g_norm) / max(1, len(nc)))
                    best_sim = max(best_sim, sim)
            if is_exact:
                exact_hits[k] += 1
            soft_sums[k] += best_sim

    total_slots = sum(counts.values())
    return {
        "n_samples": len(sroie_gts),
        "strict_json_rate": round(strict_ok / max(1, len(sroie_gts)), 4),
        "overall_exact_acc": round(sum(exact_hits.values()) / max(1, total_slots), 4),
        "overall_soft_acc": round(sum(soft_sums.values()) / max(1, total_slots), 4),
        "exact_by_field": {k: round(exact_hits[k] / max(1, counts[k]), 4) for k in field_names},
        "soft_by_field": {k: round(soft_sums[k] / max(1, counts[k]), 4) for k in field_names},
    }


# ---------------------------------------------------------------------------
# Image Preparation, IAM Page Composer & Photorealistic Camera Augmentations
# ---------------------------------------------------------------------------
def compose_iam_note_page(
    line_images: list[Any],
    target_width: int = 1024,
    ruled: bool = False,
) -> Any:
    """Compose 3-5 consecutive real IAM handwritten line images onto a realistic page."""
    from PIL import Image, ImageDraw

    margin_x = 56
    margin_y = 64
    line_gap = 28
    usable_w = target_width - 2 * margin_x

    prepared = []
    max_line_h = 110
    for img in line_images:
        rgb = img.convert("RGB")
        w, h = rgb.size
        scale = min(usable_w / max(1, w), max_line_h / max(1, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        prepared.append(rgb.resize((new_w, new_h)))

    total_h = (
        margin_y * 2
        + sum(im.size[1] for im in prepared)
        + line_gap * max(0, len(prepared) - 1)
    )
    total_h = max(total_h, 420)
    bg_color = (252, 250, 244) if ruled else (255, 255, 255)
    canvas = Image.new("RGB", (target_width, total_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    y = margin_y
    for im in prepared:
        canvas.paste(im, (margin_x, y))
        y += im.size[1]
        if ruled:
            draw.line(
                [(margin_x - 16, y + 6), (target_width - margin_x + 16, y + 6)],
                fill=(210, 224, 240),
                width=1,
            )
        y += line_gap

    return canvas


def prepare_image(
    image: Any,
    max_side: int = 1280,
    max_pixels: int | None = None,
) -> Any:
    """Convert image to RGB and bound resolution cleanly.

    When `max_pixels` is provided (v5 pixel-area budgeting for Gemma 4 `max_soft_tokens=1120`
    -> `2,580,480` native pixels), preserves full optical resolution on tall narrow receipts,
    wide tables, and portrait scans without lossy `max_side=1408` downscale-then-upscale blur.
    """
    from PIL import Image

    img = image.convert("RGB")
    w, h = img.size
    scale = 1.0
    if max_pixels is not None and w * h > max_pixels:
        scale = min(scale, math.sqrt(max_pixels / float(w * h)))
    longest = max(w, h)
    if longest > max_side:
        scale = min(scale, max_side / float(longest))
    if scale < 0.999:
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        resample = getattr(Image, "LANCZOS", Image.BICUBIC)
        img = img.resize(new_size, resample=resample)
    return img


def prepare_image_v5(
    image: Any,
    max_pixels: int = 2_580_480,
    max_side: int = 3840,
) -> Any:
    """Lossless pixel-area-budgeted resize matched to Gemma 4's 1,120 soft-token grid (48x48 px/token)."""
    return prepare_image(image, max_side=max_side, max_pixels=max_pixels)


def augment_document_image(image: Any, rng: random.Random) -> Any:
    """Apply realistic camera/scanner augmentations to a training document image.

    Preserves legibility while building invariance to real-world smartphone photos
    and office scans: mild rotation, uneven lighting gradient, contrast/brightness
    jitter, subtle Gaussian blur, and JPEG compression artifacts.
    """
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter

    img = image.convert("RGB")

    # 1. Mild rotation (±3.5 degrees) with off-white paper fill
    if rng.random() < 0.65:
        angle = rng.uniform(-3.5, 3.5)
        fill_v = rng.randint(238, 254)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(fill_v, fill_v, fill_v - 2))

    # 2. Directional lighting / soft shadow gradient (simulates phone camera lighting)
    if rng.random() < 0.55:
        arr = np.asarray(img, dtype=np.float32)
        h, w, _ = arr.shape
        axis = rng.choice(["x", "y", "diag"])
        low = rng.uniform(0.78, 0.92)
        high = rng.uniform(1.0, 1.06)
        if rng.random() < 0.5:
            low, high = high, low
        if axis == "x":
            grad = np.linspace(low, high, w, dtype=np.float32)[None, :, None]
        elif axis == "y":
            grad = np.linspace(low, high, h, dtype=np.float32)[:, None, None]
        else:
            gx = np.linspace(low, high, w, dtype=np.float32)[None, :]
            gy = np.linspace(low, high, h, dtype=np.float32)[:, None]
            grad = (0.5 * (gx + gy))[:, :, None]
        arr = np.clip(arr * grad, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    # 3. Contrast & brightness / slight ink fade jitter
    if rng.random() < 0.6:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.82, 1.18))
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.90, 1.10))

    # 4. Mild optical defocus blur
    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.75)))

    # 4b. Subtle phone-camera perspective keystone tilt (preserves legibility)
    if rng.random() < 0.30:
        w, h = img.size
        dx = int(w * rng.uniform(0.01, 0.035))
        dy = int(h * rng.uniform(0.01, 0.03))
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [
            (rng.randint(0, dx), rng.randint(0, dy)),
            (w - rng.randint(0, dx), rng.randint(0, dy)),
            (w - rng.randint(0, dx), h - rng.randint(0, dy)),
            (rng.randint(0, dx), h - rng.randint(0, dy)),
        ]
        # Solve 8-parameter projective transform coefficients for PIL PERSPECTIVE
        matrix_rows = []
        rhs = []
        for (x, y), (u, v) in zip(dst, src):
            matrix_rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
            rhs.append(u)
            matrix_rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
            rhs.append(v)
        try:
            coeffs = np.linalg.solve(
                np.asarray(matrix_rows, dtype=np.float64),
                np.asarray(rhs, dtype=np.float64),
            )
            fill_v = rng.randint(236, 252)
            img = img.transform(
                (w, h),
                Image.PERSPECTIVE,
                coeffs.tolist(),
                resample=Image.BICUBIC,
                fillcolor=(fill_v, fill_v, fill_v - 2),
            )
        except np.linalg.LinAlgError:
            pass

    # 4c. Realistic 3D cylindrical receipt / book-page wave curl + paper crease shadow
    if rng.random() < 0.28:
        arr = np.asarray(img, dtype=np.uint8)
        h, w, _ = arr.shape
        if h >= 64 and w >= 64:
            amp_y = max(1.0, h * rng.uniform(0.004, 0.012))
            freq = rng.uniform(1.0, 2.2) * math.pi
            phase = rng.uniform(0.0, 2.0 * math.pi)
            xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
            shifts = np.round(amp_y * np.sin(freq * xs + phase)).astype(np.int32)
            curled = np.empty_like(arr)
            fill_px = np.array([246, 246, 244], dtype=np.uint8)
            for col_i, sh in enumerate(shifts):
                if sh == 0:
                    curled[:, col_i] = arr[:, col_i]
                elif sh > 0:
                    curled[:sh, col_i] = fill_px
                    curled[sh:, col_i] = arr[: h - sh, col_i]
                else:
                    s = -sh
                    curled[: h - s, col_i] = arr[s:, col_i]
                    curled[h - s :, col_i] = fill_px
            # Optional horizontal thermal-receipt fold crease line
            if rng.random() < 0.5:
                cy = rng.randint(h // 5, (4 * h) // 5)
                band = max(2, h // 140)
                y0, y1 = max(0, cy - band), min(h, cy + band + 1)
                crease_profile = 1.0 - 0.14 * np.exp(-((np.arange(y0, y1) - cy) ** 2) / max(1.0, float(band**2)))
                curled[y0:y1] = np.clip(curled[y0:y1].astype(np.float32) * crease_profile[:, None, None], 0, 255).astype(np.uint8)
            img = Image.fromarray(curled)

    # 4d. Mild sensor / scanner paper grain noise
    if rng.random() < 0.25:
        arr = np.asarray(img, dtype=np.float32)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        sigma = rng.uniform(2.5, 6.5)
        arr = np.clip(arr + np_rng.normal(0.0, sigma, arr.shape), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    # 5. Realistic JPEG compression artifacting
    if rng.random() < 0.45:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(58, 86))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        img.load()

    return img


def to_gemma4_conversation(
    image: Any,
    target_json: dict[str, Any],
    instruction: str = EXTRACTION_INSTRUCTION,
) -> dict[str, Any]:
    target_str = json.dumps(target_json, ensure_ascii=False)
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": instruction},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": target_str},
                ],
            },
        ]
    }


# ---------------------------------------------------------------------------
# Strict + Lenient JSON Parsing & Evaluation Metrics
# ---------------------------------------------------------------------------
def parse_json_output(raw_text: str) -> tuple[bool, dict[str, Any] | None]:
    text = (raw_text or "").strip()
    if not text:
        return False, None

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return True, obj
        return False, None
    except json.JSONDecodeError:
        pass

    fenced = re.search(
        r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE
    )
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = text[start : end + 1]

    if candidate:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return False, obj
        except json.JSONDecodeError:
            pass

    return False, None


def _norm_token(val: Any) -> str:
    s = re.sub(r"[^\w]+", " ", _clean_str(val).lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", s.replace("_", " ")).strip()


def flatten_record(record: dict[str, Any]) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []

    fields = record.get("fields")
    if isinstance(fields, dict):
        for k, v in fields.items():
            nk, nv = _norm_token(k), _norm_token(v)
            if nk and nv:
                items.append(("field:" + nk, nv))

    checkboxes = record.get("checkboxes")
    if isinstance(checkboxes, dict):
        for k, vals in checkboxes.items():
            nk = _norm_token(k)
            if isinstance(vals, list):
                for v in vals:
                    nv = _norm_token(v)
                    if nk and nv:
                        items.append(("checkbox:" + nk, nv))
            elif isinstance(vals, str) and _norm_token(vals):
                items.append(("checkbox:" + nk, _norm_token(vals)))

    for sig in record.get("signatures") or []:
        ns = _norm_token(sig)
        if ns:
            items.append(("signature", ns))

    for note in record.get("handwritten_notes") or []:
        nn = _norm_token(note)
        if nn:
            items.append(("note", nn))

    for row in record.get("line_items") or []:
        if isinstance(row, dict):
            for k, v in row.items():
                nk, nv = _norm_token(k), _norm_token(v)
                if nk and nv:
                    items.append(("item:" + nk, nv))

    return items


def compute_record_metrics(
    pred: dict[str, Any] | None,
    gold: dict[str, Any],
) -> dict[str, float]:
    gold_items = flatten_record(gold)
    if pred is None:
        return {"exact_precision": 0.0, "exact_recall": 0.0, "exact_f1": 0.0, "soft_f1": 0.0}
    pred_items = flatten_record(pred)

    if not gold_items and not pred_items:
        return {"exact_precision": 1.0, "exact_recall": 1.0, "exact_f1": 1.0, "soft_f1": 1.0}
    if not gold_items or not pred_items:
        return {"exact_precision": 0.0, "exact_recall": 0.0, "exact_f1": 0.0, "soft_f1": 0.0}

    gold_c = Counter(gold_items)
    pred_c = Counter(pred_items)
    exact_overlap = sum((gold_c & pred_c).values())
    exact_p = exact_overlap / len(pred_items)
    exact_r = exact_overlap / len(gold_items)
    exact_f1 = (2 * exact_p * exact_r / (exact_p + exact_r)) if (exact_p + exact_r) > 0 else 0.0

    used_pred: set[int] = set()
    soft_score_sum = 0.0
    for g_slot, g_val in gold_items:
        best_j = -1
        best_sim = 0.0
        g_prefix = g_slot.split(":", 1)[0]
        for j, (p_slot, p_val) in enumerate(pred_items):
            if j in used_pred:
                continue
            p_prefix = p_slot.split(":", 1)[0]
            if p_prefix != g_prefix:
                continue
            if p_slot == g_slot:
                key_sim = 1.0
            else:
                key_sim = SequenceMatcher(None, g_slot, p_slot).ratio()
                if key_sim < 0.80:
                    continue
            val_sim = SequenceMatcher(None, g_val, p_val).ratio()
            combined = key_sim * val_sim
            if combined > best_sim:
                best_sim = combined
                best_j = j
        if best_j != -1 and best_sim >= 0.5:
            used_pred.add(best_j)
            soft_score_sum += best_sim

    soft_p = soft_score_sum / len(pred_items)
    soft_r = soft_score_sum / len(gold_items)
    soft_f1 = (2 * soft_p * soft_r / (soft_p + soft_r)) if (soft_p + soft_r) > 0 else 0.0

    return {
        "exact_precision": exact_p,
        "exact_recall": exact_r,
        "exact_f1": exact_f1,
        "soft_f1": soft_f1,
    }


def evaluate_batch(
    raw_predictions: list[str],
    gold_records: list[dict[str, Any]],
    sources: list[str] | None = None,
) -> dict[str, Any]:
    assert len(raw_predictions) == len(gold_records), "Predictions and gold length mismatch."
    n = len(gold_records)
    if n == 0:
        return {}
    if sources is None:
        sources = [g.get("document_type", "unknown") for g in gold_records]

    strict_ok = 0
    lenient_ok = 0
    schema_ok = 0
    style_ok = 0
    exact_f1s: list[float] = []
    soft_f1s: list[float] = []
    by_style_exact: dict[str, list[float]] = {}
    by_style_soft: dict[str, list[float]] = {}
    by_source_soft: dict[str, list[float]] = {}

    for raw, gold, src in zip(raw_predictions, gold_records, sources):
        is_strict, parsed = parse_json_output(raw)
        strict_ok += int(is_strict)
        lenient_ok += int(parsed is not None)

        if parsed is not None:
            schema_ok += int(all(k in parsed for k in REQUIRED_TOP_LEVEL_KEYS))
            if _norm_token(parsed.get("writing_style", "")) == _norm_token(
                gold.get("writing_style", "")
            ):
                style_ok += 1

        m = compute_record_metrics(parsed, gold)
        exact_f1s.append(m["exact_f1"])
        soft_f1s.append(m["soft_f1"])

        style = gold.get("writing_style", "unknown")
        by_style_exact.setdefault(style, []).append(m["exact_f1"])
        by_style_soft.setdefault(style, []).append(m["soft_f1"])
        by_source_soft.setdefault(src, []).append(m["soft_f1"])

    return {
        "n_samples": n,
        "strict_json_rate": round(strict_ok / n, 4),
        "parseable_json_rate": round(lenient_ok / n, 4),
        "schema_adherence_rate": round(schema_ok / n, 4),
        "writing_style_accuracy": round(style_ok / n, 4),
        "overall_exact_f1": round(sum(exact_f1s) / n, 4),
        "overall_soft_f1": round(sum(soft_f1s) / n, 4),
        "exact_f1_by_writing_style": {
            k: round(sum(v) / len(v), 4) for k, v in sorted(by_style_exact.items())
        },
        "soft_f1_by_writing_style": {
            k: round(sum(v) / len(v), 4) for k, v in sorted(by_style_soft.items())
        },
        "soft_f1_by_source": {
            k: round(sum(v) / len(v), 4) for k, v in sorted(by_source_soft.items())
        },
    }


# ---------------------------------------------------------------------------
# Stage-2 GRPO Verifiable Reward Functions
# ---------------------------------------------------------------------------
def _parse_money(val: Any) -> float | None:
    """Parse international currency strings (`$1,234.50`, `105,34 €`, `75,000`)."""
    s = _clean_str(val)
    if not s:
        return None
    s = re.sub(r"[^\d.,\-]", "", s)
    if not s or not re.search(r"\d", s):
        return None
    # Handle European decimal comma (`105,34` or `1.234,50`) vs US (`1,234.50`)
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) == 2:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _extract_completion_text(completion: Any) -> str:
    """Extract raw assistant text from TRL GRPO completion (str or list[dict])."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict):
            content = first.get("content", "")
            if isinstance(content, list):
                return "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            return str(content)
        return str(first)
    return str(completion or "")


def reward_json_schema(completions: list[Any], **kwargs: Any) -> list[float]:
    """Reward strict valid JSON + exact 8-key schema + valid writing_style."""
    scores: list[float] = []
    for comp in completions:
        text = _extract_completion_text(comp)
        is_strict, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(-1.0)
            continue
        score = 0.6 if is_strict else 0.1
        if set(parsed.keys()) == set(REQUIRED_TOP_LEVEL_KEYS):
            score += 0.3
        elif all(k in parsed for k in REQUIRED_TOP_LEVEL_KEYS):
            score += 0.15
        if parsed.get("writing_style") in ("printed", "handwritten", "mixed"):
            score += 0.1
        scores.append(round(score, 4))
    return scores


def reward_extraction_f1(
    completions: list[Any],
    gold_json: list[str],
    **kwargs: Any,
) -> list[float]:
    """Reward exact + OCR-aware soft F1 and writing-style accuracy against gold."""
    scores: list[float] = []
    for comp, g_str in zip(completions, gold_json):
        text = _extract_completion_text(comp)
        _, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(0.0)
            continue
        gold = json.loads(g_str) if isinstance(g_str, str) else g_str
        m = compute_record_metrics(parsed, gold)
        f1_blend = 0.4 * m["exact_f1"] + 0.6 * m["soft_f1"]
        style_bonus = 0.25 if parsed.get("writing_style") == gold.get("writing_style") else 0.0
        scores.append(round(2.0 * f1_blend + style_bonus, 4))
    return scores


def reward_arithmetic_consistency(completions: list[Any], **kwargs: Any) -> list[float]:
    """Reward arithmetic reconciliation: sum(line_items) ~= totals AND qty * unit_price ~= price."""
    scores: list[float] = []
    for comp in completions:
        text = _extract_completion_text(comp)
        _, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(0.0)
            continue
        scores.append(_score_arithmetic_dict(parsed))
    return scores


def _score_arithmetic_dict(parsed: dict[str, Any]) -> float:
    """Reference-free arithmetic consistency score in [-0.15, +0.4]."""
    items = parsed.get("line_items") or []
    fields = parsed.get("fields") or {}
    if not isinstance(items, list) or len(items) < 1 or not isinstance(fields, dict):
        return 0.0

    # Check 1: Sum of line item prices vs extracted subtotal/total
    item_prices = []
    row_checks = 0
    row_passes = 0
    for row in items:
        if not isinstance(row, dict):
            continue
        p = _parse_money(row.get("price") or row.get("net_worth"))
        if p is not None and p >= 0:
            item_prices.append(p)
        q = _parse_money(row.get("quantity"))
        up = _parse_money(row.get("unit_price"))
        if q is not None and up is not None and p is not None and q > 0 and up > 0:
            row_checks += 1
            expected = q * up
            if abs(expected - p) / max(p, expected, 1e-6) <= 0.03:
                row_passes += 1

    total_score: float | None = None
    if item_prices:
        item_sum = sum(item_prices)
        candidate_totals = []
        for k, v in fields.items():
            kl = k.lower()
            if any(t in kl for t in ("total", "subtotal", "gross", "net_worth", "amount due", "balance due")):
                num = _parse_money(v)
                if num is not None and num > 0:
                    candidate_totals.append(num)
        if candidate_totals:
            rel_errs = [abs(item_sum - tot) / max(tot, 1e-6) for tot in candidate_totals]
            best_err = min(rel_errs)
            if best_err <= 0.02:
                total_score = 0.4
            elif best_err <= 0.15:
                total_score = 0.1
            else:
                total_score = -0.15

    row_score: float | None = None
    if row_checks > 0:
        row_acc = row_passes / row_checks
        row_score = round(-0.15 + 0.55 * row_acc, 4)

    if total_score is not None and row_score is not None:
        return round(0.6 * total_score + 0.4 * row_score, 4)
    if total_score is not None:
        return total_score
    if row_score is not None:
        return row_score
    return 0.0


def reward_no_column_duplication(completions: list[Any], **kwargs: Any) -> list[float]:
    """Penalize repeating identical long values across 3+ distinct keys (fixes multi-column collapse)."""
    scores: list[float] = []
    for comp in completions:
        text = _extract_completion_text(comp)
        _, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(0.0)
            continue
        scores.append(_score_no_duplication_dict(parsed))
    return scores


def _score_no_duplication_dict(parsed: dict[str, Any]) -> float:
    fields = parsed.get("fields") or {}
    if not isinstance(fields, dict) or len(fields) < 3:
        return 0.2
    long_vals = [_norm_token(v) for v in fields.values() if len(_norm_token(v)) >= 25]
    if not long_vals:
        return 0.2
    most_common_count = Counter(long_vals).most_common(1)[0][1]
    if most_common_count >= 3:
        return -0.8
    if most_common_count == 2:
        return -0.2
    return 0.2


def _extract_numeric_id_tokens(record: dict[str, Any]) -> Counter[str]:
    """Extract normalized digit-bearing tokens (prices, IDs, dates, invoice/account numbers)."""
    tokens: list[str] = []
    for _, val in flatten_record(record):
        # Extract standalone numbers / alphanumeric IDs containing >= 2 digits
        for tok in val.split():
            digits = re.sub(r"\D", "", tok)
            if len(digits) >= 2:
                tokens.append(tok)
    return Counter(tokens)


def reward_exact_numbers(
    completions: list[Any],
    gold_json: list[str],
    **kwargs: Any,
) -> list[float]:
    """Reward exact precision/recall on digit-bearing tokens (prices, totals, IDs, dates)."""
    scores: list[float] = []
    for comp, g_str in zip(completions, gold_json):
        text = _extract_completion_text(comp)
        _, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(-0.4)
            continue
        gold = json.loads(g_str) if isinstance(g_str, str) else g_str
        g_nums = _extract_numeric_id_tokens(gold)
        p_nums = _extract_numeric_id_tokens(parsed)
        if not g_nums and not p_nums:
            scores.append(0.2)
            continue
        if not g_nums or not p_nums:
            scores.append(-0.3)
            continue
        overlap = sum((g_nums & p_nums).values())
        prec = overlap / sum(p_nums.values())
        rec = overlap / sum(g_nums.values())
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        # Map [0.0, 1.0] -> [-0.4, +0.8]
        scores.append(round(-0.4 + 1.2 * f1, 4))
    return scores


def reward_table_completeness(
    completions: list[Any],
    gold_json: list[str],
    **kwargs: Any,
) -> list[float]:
    """Reward accurate line_items row count and penalize dropping tables or hallucinating rows."""
    scores: list[float] = []
    for comp, g_str in zip(completions, gold_json):
        text = _extract_completion_text(comp)
        _, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(-0.4)
            continue
        gold = json.loads(g_str) if isinstance(g_str, str) else g_str
        g_rows = gold.get("line_items") or []
        p_rows = parsed.get("line_items") or []
        if not isinstance(p_rows, list):
            scores.append(-0.5)
            continue
        gn, pn = len(g_rows), len(p_rows)
        if gn == 0:
            scores.append(0.2 if pn == 0 else -0.4)
            continue
        if pn == 0:
            # Dropped the entire table!
            scores.append(-0.6)
            continue
        count_ratio = min(gn, pn) / max(gn, pn)
        # Measure cell-level slot F1 restricted to line_items only
        g_only = empty_schema(gold.get("document_type", ""), gold.get("writing_style", "printed"))
        p_only = empty_schema(parsed.get("document_type", ""), parsed.get("writing_style", "printed"))
        g_only["line_items"] = g_rows
        p_only["line_items"] = p_rows
        cell_f1 = compute_record_metrics(p_only, g_only)["soft_f1"]
        scores.append(round(-0.3 + 0.9 * (0.4 * count_ratio + 0.6 * cell_f1), 4))
    return scores


def _flatten_verbatim_slots(record: dict[str, Any]) -> Counter[str]:
    """Case- and punctuation-preserving slot tokens for verbatim OCR fidelity reward."""
    slots: list[str] = []
    if record.get("title"):
        slots.append(f"title::{str(record['title']).strip()}")
    if isinstance(record.get("fields"), dict):
        for k, v in record["fields"].items():
            ks, vs = str(k).strip(), str(v).strip()
            if ks and vs:
                slots.append(f"f::{ks}={vs}")
    if isinstance(record.get("handwritten_notes"), list):
        for line in record["handwritten_notes"]:
            ls = str(line).strip()
            if ls:
                slots.append(f"n::{ls}")
    if isinstance(record.get("line_items"), list):
        for item in record["line_items"]:
            if isinstance(item, dict):
                for k, v in item.items():
                    ks, vs = str(k).strip(), str(v).strip()
                    if ks and vs:
                        slots.append(f"li::{ks}={vs}")
    return Counter(slots)


def reward_verbatim_preservation(
    completions: list[Any],
    gold_json: list[str],
    **kwargs: Any,
) -> list[float]:
    """Reward exact verbatim punctuation, casing, and spelling fidelity (FUNSD/GNHK/IAM Exact F1)."""
    scores: list[float] = []
    for comp, g_str in zip(completions, gold_json):
        text = _extract_completion_text(comp)
        _, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(-0.3)
            continue
        gold = json.loads(g_str) if isinstance(g_str, str) else g_str
        g_slots = _flatten_verbatim_slots(gold)
        p_slots = _flatten_verbatim_slots(parsed)
        if not g_slots and not p_slots:
            scores.append(0.2)
            continue
        if not g_slots or not p_slots:
            scores.append(-0.3)
            continue
        overlap = sum((g_slots & p_slots).values())
        prec = overlap / sum(p_slots.values())
        rec = overlap / sum(g_slots.values())
        vf1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        # Map [0.0, 1.0] -> [-0.3, +0.7]
        scores.append(round(-0.3 + 1.0 * vf1, 4))
    return scores


def reward_conciseness_and_line_fidelity(
    completions: list[Any],
    gold_json: list[str],
    **kwargs: Any,
) -> list[float]:
    """Reward accurate handwritten line-break counts (GNHK/IAM) and penalize extra/hallucinated form keys (FUNSD)."""
    scores: list[float] = []
    for comp, g_str in zip(completions, gold_json):
        text = _extract_completion_text(comp)
        _, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(-0.3)
            continue
        gold = json.loads(g_str) if isinstance(g_str, str) else g_str
        g_notes = gold.get("handwritten_notes") or []
        p_notes = parsed.get("handwritten_notes") or []
        g_fields = gold.get("fields") or {}
        p_fields = parsed.get("fields") or {}

        if g_notes and isinstance(p_notes, list):
            gn, pn = len(g_notes), len(p_notes)
            if pn == 0:
                scores.append(-0.4)
                continue
            line_ratio = min(gn, pn) / max(gn, pn)
            # Also check average line-by-line similarity in reading order
            aligned_sims = [
                SequenceMatcher(None, _norm_token(gl), _norm_token(pl)).ratio()
                for gl, pl in zip(g_notes, p_notes)
            ]
            order_sim = sum(aligned_sims) / max(gn, pn)
            scores.append(round(-0.25 + 0.75 * (0.45 * line_ratio + 0.55 * order_sim), 4))
        elif g_fields and isinstance(p_fields, dict):
            gn, pn = len(g_fields), len(p_fields)
            if pn == 0:
                scores.append(-0.4)
                continue
            # Specifically penalize bloated extra keys (e.g. blank form slots) while rewarding exact key count
            ratio = min(gn, pn) / max(gn, pn)
            over_pen = max(0.0, (pn - gn) / max(1, gn))
            val = -0.2 + 0.65 * ratio - 0.25 * min(1.0, over_pen)
            scores.append(round(max(-0.4, min(0.45, val)), 4))
        else:
            scores.append(0.15)
    return scores


# ---------------------------------------------------------------------------
# Inference-Time Arithmetic-Verified Best-of-N Self-Consistency Consensus
# ---------------------------------------------------------------------------
def select_best_of_n_consensus(
    raw_candidates: list[str],
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Select and polish the best JSON extraction from N candidate generations.

    Reference-free (works on any unseen document):
      1. Filters to strict schema-valid candidates (falling back to any parseable JSON).
      2. Scores each candidate by pairwise consensus F1 with all other candidates,
         plus arithmetic self-consistency (qty*unit_price and sum==total) and
         anti-duplication checks.
      3. Polishes the winning anchor candidate via strict majority voting (>50% agreement)
         on top-level metadata (`document_type`, `writing_style`), exact field values,
         and aligned line-item cells.
    """
    if not raw_candidates:
        return None, "", {"n_candidates": 0, "n_valid": 0, "winner_idx": -1}

    valid: list[tuple[int, dict[str, Any], str]] = []
    fallback: list[tuple[int, dict[str, Any], str]] = []

    for idx, raw in enumerate(raw_candidates):
        is_strict, parsed = parse_json_output(raw)
        if parsed is None:
            continue
        schema_ok = (
            set(parsed.keys()) == set(REQUIRED_TOP_LEVEL_KEYS)
            and parsed.get("writing_style") in ("printed", "handwritten", "mixed")
            and isinstance(parsed.get("fields"), dict)
            and isinstance(parsed.get("line_items"), list)
        )
        if is_strict and schema_ok:
            valid.append((idx, parsed, raw))
        else:
            fallback.append((idx, parsed, raw))

    pool = valid if valid else fallback
    if not pool:
        return None, raw_candidates[0], {"n_candidates": len(raw_candidates), "n_valid": 0, "winner_idx": 0}

    if len(pool) == 1:
        idx, parsed, raw = pool[0]
        return (
            parsed,
            json.dumps(parsed, ensure_ascii=False),
            {"n_candidates": len(raw_candidates), "n_valid": len(valid), "winner_idx": idx, "polished_slots": 0},
        )

    # Pairwise consensus + reference-free verification scores
    scores: list[float] = []
    k = len(pool)
    for i in range(k):
        idx_i, doc_i, _ = pool[i]
        pair_sims = []
        for j in range(k):
            if i == j:
                continue
            m = compute_record_metrics(doc_i, pool[j][1])
            pair_sims.append(0.5 * m["exact_f1"] + 0.5 * m["soft_f1"])
        consensus = sum(pair_sims) / max(1, len(pair_sims))
        math_bonus = 0.08 * _score_arithmetic_dict(doc_i)
        dup_bonus = 0.03 * _score_no_duplication_dict(doc_i)
        greedy_tiebreak = 0.015 if idx_i == 0 else 0.0
        scores.append(consensus + math_bonus + dup_bonus + greedy_tiebreak)

    best_pos = max(range(k), key=lambda i: scores[i])
    winner_idx, winner_doc, _ = pool[best_pos]
    polished = json.loads(json.dumps(winner_doc))
    majority = (k // 2) + 1
    polished_slots = 0

    # 1. Strict majority vote on writing_style and document_type
    for meta_key in ("writing_style", "document_type"):
        vals = [d.get(meta_key) for _, d, _ in pool if isinstance(d.get(meta_key), str) and d.get(meta_key)]
        if vals:
            top_val, cnt = Counter(vals).most_common(1)[0]
            if cnt >= majority and polished.get(meta_key) != top_val:
                polished[meta_key] = top_val
                polished_slots += 1

    # 2. Strict majority polish on field values (preserving anchor keys)
    if isinstance(polished.get("fields"), dict):
        # Also recover any field key present in a strict majority of candidates
        key_presence = Counter()
        for _, d, _ in pool:
            if isinstance(d.get("fields"), dict):
                for fk in d["fields"].keys():
                    key_presence[fk] += 1
        candidate_keys = list(polished["fields"].keys())
        for fk, cnt in key_presence.items():
            if cnt >= majority and fk not in polished["fields"]:
                candidate_keys.append(fk)

        for fk in candidate_keys:
            vals = [
                str(d["fields"][fk])
                for _, d, _ in pool
                if isinstance(d.get("fields"), dict) and fk in d["fields"] and _clean_str(d["fields"][fk])
            ]
            if len(vals) < majority:
                continue
            top_val, cnt = Counter(vals).most_common(1)[0]
            if cnt >= majority and polished["fields"].get(fk) != top_val:
                polished["fields"][fk] = top_val
                polished_slots += 1

    # 3. Strict majority polish on line_items cells among candidates with matching row count
    w_items = polished.get("line_items") or []
    if isinstance(w_items, list) and w_items:
        same_len_tables = [
            d["line_items"]
            for _, d, _ in pool
            if isinstance(d.get("line_items"), list) and len(d["line_items"]) == len(w_items)
        ]
        if len(same_len_tables) >= majority:
            t_maj = (len(same_len_tables) // 2) + 1
            for r_idx, row in enumerate(w_items):
                if not isinstance(row, dict):
                    continue
                for col in list(row.keys()):
                    cvals = [
                        str(tbl[r_idx][col])
                        for tbl in same_len_tables
                        if isinstance(tbl[r_idx], dict) and col in tbl[r_idx] and _clean_str(tbl[r_idx][col])
                    ]
                    if len(cvals) >= t_maj:
                        top_cval, ccnt = Counter(cvals).most_common(1)[0]
                        if ccnt >= t_maj and row[col] != top_cval:
                            row[col] = top_cval
                            polished_slots += 1

    return (
        polished,
        json.dumps(polished, ensure_ascii=False),
        {
            "n_candidates": len(raw_candidates),
            "n_valid": len(valid),
            "winner_idx": winner_idx,
            "winner_score": round(scores[best_pos], 4),
            "polished_slots": polished_slots,
        },
    )


# ---------------------------------------------------------------------------
# v5 Apex Extensions: FUNSD+, Counterfactual Blank Masking, 7-Lang XFUND,
# Multi-Page Stitching, Dynamic Custom Schemas, Spatial Grounding,
# Hard-Negative DPO Pairs, & Multi-GRPO Independent Z-Norm Unit-Test Rewards
# ---------------------------------------------------------------------------
def extract_funsd_word_tokens(sample_or_words: Any) -> Counter[str]:
    """Extract normalized alphanumeric tokens (>=3 chars) for strict train/test deduplication."""
    words: list[str] = []
    if isinstance(sample_or_words, dict):
        if "words" in sample_or_words and isinstance(sample_or_words["words"], list):
            words = [str(w) for w in sample_or_words["words"]]
        elif "text_output" in sample_or_words:
            raw = sample_or_words["text_output"]
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            for item in (parsed or {}).get("form") or []:
                if isinstance(item, dict) and item.get("text"):
                    words.append(str(item["text"]))
    elif isinstance(sample_or_words, list):
        words = [str(w) for w in sample_or_words]

    toks: list[str] = []
    for w in words:
        for t in _norm_token(w).split():
            if len(t) >= 3:
                toks.append(t)
    return Counter(toks)


def is_leak_free_from_test(
    cand_tokens: Counter[str],
    test_token_sets: list[Counter[str]],
    max_jaccard: float = 0.42,
) -> bool:
    """Ensure zero document overlap between `konfuzio/funsd_plus` train and official FUNSD test."""
    if not cand_tokens:
        return True
    cand_keys = set(cand_tokens.keys())
    for te in test_token_sets:
        if not te:
            continue
        te_keys = set(te.keys())
        inter = len(cand_keys & te_keys)
        union = len(cand_keys | te_keys)
        if union > 0 and (inter / union) >= max_jaccard:
            return False
    return True


def normalize_funsd_form_with_boxes(
    sample: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[str, list[list[float]]]]]:
    """Normalize `davidle7/funsd-json` while returning `(target, [(field_key, [boxes])])`."""
    raw = sample["text_output"]
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    form = parsed.get("form") or []
    by_id = {item["id"]: item for item in form if isinstance(item, dict) and "id" in item}

    def _box_sort_key(item: dict[str, Any]) -> tuple[int, int]:
        box = item.get("box") or [0, 0, 0, 0]
        if isinstance(box, (list, tuple)) and len(box) >= 2:
            return (int(box[1]) // 12, int(box[0]))
        return (0, 0)

    headers = sorted(
        [item for item in form if isinstance(item, dict) and item.get("label") == "header" and _clean_str(item.get("text"))],
        key=_box_sort_key,
    )
    title = _clean_str(headers[0]["text"]) if headers else "Scanned Form"
    out = empty_schema(document_type="scanned_form", writing_style="mixed", title=title)
    answer_boxes: list[tuple[str, list[list[float]]]] = []

    questions = sorted(
        [item for item in form if isinstance(item, dict) and item.get("label") == "question"],
        key=_box_sort_key,
    )
    seen_keys: Counter[str] = Counter()
    for item in questions:
        q_text = _clean_key(item.get("text", ""))
        if not q_text:
            continue
        answer_nodes: list[dict[str, Any]] = []
        seen_dst: set[Any] = set()
        for link in item.get("linking") or []:
            if not (isinstance(link, (list, tuple)) and len(link) == 2):
                continue
            src_id, dst_id = link
            if src_id != item["id"] or dst_id in seen_dst or dst_id not in by_id:
                continue
            target_node = by_id[dst_id]
            if target_node.get("label") != "answer":
                continue
            if _clean_str(target_node.get("text")):
                seen_dst.add(dst_id)
                answer_nodes.append(target_node)

        if answer_nodes:
            answer_nodes.sort(key=_box_sort_key)
            ans_text = " | ".join(_clean_str(n["text"]) for n in answer_nodes)
            seen_keys[q_text] += 1
            key_name = q_text if seen_keys[q_text] == 1 else f"{q_text} ({seen_keys[q_text]})"
            out["fields"][key_name] = ans_text
            boxes = [
                [float(c) for c in n["box"][:4]]
                for n in answer_nodes
                if isinstance(n.get("box"), (list, tuple)) and len(n["box"]) >= 4
            ]
            if boxes:
                answer_boxes.append((key_name, boxes))

    return out, answer_boxes


def normalize_funsd_plus_form(
    sample: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[str, list[list[float]]]]]:
    """Normalize `konfuzio/funsd_plus` (`labels`: 0=other, 1=header, 2=question, 3=answer).

    Returns `(target_record, answer_boxes_by_key)`.
    """
    words = sample.get("words") or []
    bboxes = sample.get("bboxes") or []
    labels = sample.get("labels") or []
    grouped = sample.get("grouped_words") or []
    linked = sample.get("linked_groups") or []

    entities: list[dict[str, Any]] = []
    for g_idx, w_indices in enumerate(grouped):
        if not w_indices:
            continue
        valid_i = [i for i in w_indices if 0 <= i < len(words)]
        if not valid_i:
            continue
        txt = _clean_str(" ".join(str(words[i]) for i in valid_i))
        lbl = int(labels[valid_i[0]]) if valid_i[0] < len(labels) else 0
        xs1, ys1, xs2, ys2 = [], [], [], []
        for i in valid_i:
            if i < len(bboxes) and len(bboxes[i]) >= 4:
                b = bboxes[i]
                xs1.append(float(b[0]))
                ys1.append(float(b[1]))
                xs2.append(float(b[2]))
                ys2.append(float(b[3]))
        box = [min(xs1), min(ys1), max(xs2), max(ys2)] if xs1 else [0.0, 0.0, 0.0, 0.0]
        entities.append({"id": g_idx, "text": txt, "label": lbl, "box": box})

    by_id = {e["id"]: e for e in entities}

    def _sort_key(e: dict[str, Any]) -> tuple[int, int]:
        return (int(e["box"][1]) // 14, int(e["box"][0]))

    headers = sorted([e for e in entities if e["label"] == 1 and e["text"]], key=_sort_key)
    title = headers[0]["text"] if headers else "Scanned Form"
    out = empty_schema(document_type="scanned_form", writing_style="mixed", title=title)
    answer_boxes: list[tuple[str, list[list[float]]]] = []

    q_to_answers: dict[int, list[int]] = {}
    for chain in linked:
        if not isinstance(chain, list) or len(chain) < 2:
            continue
        qs = [gid for gid in chain if gid in by_id and by_id[gid]["label"] == 2 and by_id[gid]["text"]]
        ans = [gid for gid in chain if gid in by_id and by_id[gid]["label"] == 3 and by_id[gid]["text"]]
        for qid in qs:
            bucket = q_to_answers.setdefault(qid, [])
            for aid in ans:
                if aid not in bucket:
                    bucket.append(aid)

    questions = sorted([by_id[qid] for qid in q_to_answers.keys()], key=_sort_key)
    seen_keys: Counter[str] = Counter()
    for q_ent in questions:
        q_text = _clean_key(q_ent["text"])
        if not q_text:
            continue
        a_ents = sorted([by_id[aid] for aid in q_to_answers[q_ent["id"]]], key=_sort_key)
        if not a_ents:
            continue
        ans_text = " | ".join(a["text"] for a in a_ents if a["text"])
        if not ans_text:
            continue
        seen_keys[q_text] += 1
        key_name = q_text if seen_keys[q_text] == 1 else f"{q_text} ({seen_keys[q_text]})"
        out["fields"][key_name] = ans_text
        boxes = [a["box"] for a in a_ents if a["box"][2] > a["box"][0] and a["box"][3] > a["box"][1]]
        if boxes:
            answer_boxes.append((key_name, boxes))

    return out, answer_boxes


def make_blank_masked_form_view(
    image: Any,
    target: dict[str, Any],
    answer_boxes: list[tuple[str, list[list[float]]]],
    rng: random.Random,
    erase_fraction: float = 0.65,
) -> tuple[Any, dict[str, Any]] | None:
    """Create a counterfactual partially-blank scanned form by whiting out answer boxes with local paper color.

    Leaves all printed field prompts, underlines, colons, and sub-labels intact while removing
    ONLY the whited-out answers from `target['fields']` — directly curing FUNSD blank-slot over-prediction.
    """
    import numpy as np
    from PIL import Image

    if not answer_boxes or not target.get("fields"):
        return None

    candidates = [kb for kb in answer_boxes if kb[0] in target["fields"] and kb[1]]
    if len(candidates) < 2:
        return None

    # Erase between 45% and 85% of filled fields (keeping >=1 filled field so `has_extracted_content` holds,
    # or occasionally erasing all but 1 field on sparse forms).
    n_erase = max(1, min(len(candidates) - 1, int(round(len(candidates) * erase_fraction))))
    to_erase = rng.sample(candidates, k=n_erase)

    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    h, w, _ = arr.shape
    new_target = json.loads(json.dumps(target))

    for key_name, boxes in to_erase:
        for bx in boxes:
            x1 = max(0, min(w - 1, int(math.floor(bx[0])) - 1))
            y1 = max(0, min(h - 1, int(math.floor(bx[1])) - 1))
            x2 = max(x1 + 1, min(w, int(math.ceil(bx[2])) + 1))
            y2 = max(y1 + 1, min(h, int(math.ceil(bx[3])) + 1))
            # Estimate local paper background color from 4px border ring outside the answer box
            rx1, ry1 = max(0, x1 - 5), max(0, y1 - 5)
            rx2, ry2 = min(w, x2 + 5), min(h, y2 + 5)
            ring_pixels = []
            if ry1 < y1:
                ring_pixels.append(arr[ry1:y1, rx1:rx2].reshape(-1, 3))
            if y2 < ry2:
                ring_pixels.append(arr[y2:ry2, rx1:rx2].reshape(-1, 3))
            if ring_pixels:
                ring = np.concatenate(ring_pixels, axis=0)
                # Take bright 75th-percentile paper tone so adjacent dark gridlines don't darken fill
                bg = np.percentile(ring, 78, axis=0).astype(np.uint8)
            else:
                bg = np.array([246, 246, 244], dtype=np.uint8)
            arr[y1:y2, x1:x2] = bg
        new_target["fields"].pop(key_name, None)

    if not has_extracted_content(new_target):
        return None
    return Image.fromarray(arr), new_target


def normalize_xfund_multilingual_form(
    doc_entry: dict[str, Any],
    lang: str = "multilingual",
) -> dict[str, Any]:
    """Normalize a multilingual real scanned form (`zh, ja, es, fr, it, de, pt`) from `FrancophonIA/XFUND`."""
    form = doc_entry.get("document") or []
    by_id = {item["id"]: item for item in form if isinstance(item, dict) and "id" in item}

    def _box_sort_key(item: dict[str, Any]) -> tuple[int, int]:
        box = item.get("box") or [0, 0, 0, 0]
        if isinstance(box, (list, tuple)) and len(box) >= 2:
            return (int(box[1]) // 14, int(box[0]))
        return (0, 0)

    headers = sorted(
        [item for item in form if isinstance(item, dict) and item.get("label") == "header" and _clean_str(item.get("text"))],
        key=_box_sort_key,
    )
    title = _clean_str(headers[0]["text"]) if headers else None
    out = empty_schema(document_type="scanned_form", writing_style="mixed", title=title)

    questions = sorted(
        [item for item in form if isinstance(item, dict) and item.get("label") == "question"],
        key=_box_sort_key,
    )
    seen_keys: Counter[str] = Counter()
    for item in questions:
        q_text = _clean_key(item.get("text", "")).rstrip("：")
        if not q_text:
            continue
        answer_nodes: list[dict[str, Any]] = []
        seen_dst: set[Any] = set()
        for link in item.get("linking") or []:
            if not (isinstance(link, (list, tuple)) and len(link) == 2):
                continue
            src_id, dst_id = link
            other_id = dst_id if src_id == item["id"] else (src_id if dst_id == item["id"] else None)
            if other_id is None or other_id in seen_dst or other_id not in by_id:
                continue
            target_node = by_id[other_id]
            if target_node.get("label") != "answer":
                continue
            if _clean_str(target_node.get("text")):
                seen_dst.add(other_id)
                answer_nodes.append(target_node)

        if answer_nodes:
            answer_nodes.sort(key=_box_sort_key)
            ans_text = " | ".join(_clean_str(n["text"]) for n in answer_nodes)
            seen_keys[q_text] += 1
            key_name = q_text if seen_keys[q_text] == 1 else f"{q_text} ({seen_keys[q_text]})"
            out["fields"][key_name] = ans_text

    return out


# ---------------------------------------------------------------------------
# Dynamic Custom-Schema Mode (NuExtract-Style Template + Negative Fields)
# ---------------------------------------------------------------------------
CUSTOM_SCHEMA_INSTRUCTION_PREFIX = (
    "You are a precision document-to-JSON extraction engine.\n"
    "Extract ONLY the information requested by the following JSON template from this document image.\n"
    "Rules:\n"
    "- Return ONLY a single valid JSON object matching the exact keys and structure of the template.\n"
    "- Transcribe extracted strings/numbers accurately from the document.\n"
    "- If a requested field is NOT present or is blank on the document, set its value to null (or [] for lists) — NEVER guess or hallucinate.\n\n"
    "JSON Template:\n"
)

_NEGATIVE_DISTRACTOR_KEYS = (
    "purchase_order_id",
    "swift_bic_code",
    "loyalty_member_id",
    "passport_number",
    "tracking_number",
    "department_approval_code",
    "fax_extension",
    "discount_coupon_code",
    "patient_mrn",
    "vat_registration_id",
)


def build_custom_schema_prompt(schema_template: dict[str, Any]) -> str:
    return CUSTOM_SCHEMA_INSTRUCTION_PREFIX + json.dumps(schema_template, ensure_ascii=False, indent=2)


def normalize_mall_receipt_custom(
    sample: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Build a Dynamic Custom-Schema `(instruction, target_json)` pair from `CC1984/mall_receipt_extraction_dataset`.

    Trains real photographed CJK/Latin receipt OCR + exact null abstention on missing fields
    without colliding with Canonical 8-key `line_items` extraction.
    """
    raw = sample.get("ground_truth") or "{}"
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    gt = parsed.get("gt_parse", parsed) if isinstance(parsed, dict) else {}
    if not isinstance(gt, dict) or not gt:
        return None

    template = {
        "shop_name": "string | null",
        "price": "string | null",
        "paid_at": "string | null",
        "paid_type": "string | null",
        "order_id": "string | null",
    }
    target: dict[str, Any] = {}
    has_any = False
    for k in template:
        v = gt.get(k)
        v_str = _clean_str(v) if v is not None else ""
        if v_str:
            target[k] = v_str
            has_any = True
        else:
            target[k] = None
    if not has_any:
        return None
    return build_custom_schema_prompt(template), target


def build_custom_schema_view(
    target_8key: dict[str, Any],
    rng: random.Random,
) -> tuple[str, dict[str, Any]] | None:
    """Synthesize a dynamic NuExtract-style `(prompt, custom_target)` view from any 8-key document record.

    Includes randomized field subsets, compact `columns + rows` table option (50% of tables),
    and 1-2 negative distractor keys that DO NOT exist on the page and must resolve to `null`.
    """
    fields = target_8key.get("fields") or {}
    items = target_8key.get("line_items") or []
    notes = target_8key.get("handwritten_notes") or []
    if not fields and not items and not notes:
        return None

    template: dict[str, Any] = {}
    custom_out: dict[str, Any] = {}

    if target_8key.get("title") is not None or rng.random() < 0.4:
        t_key = rng.choice(["document_title", "header_title", "title"])
        template[t_key] = "string | null"
        custom_out[t_key] = target_8key.get("title")

    if fields:
        f_keys = list(fields.keys())
        k_take = rng.randint(max(1, min(2, len(f_keys))), min(8, len(f_keys)))
        chosen = rng.sample(f_keys, k=k_take)
        # Preserve original visual order among chosen keys
        chosen_set = set(chosen)
        for fk in f_keys:
            if fk in chosen_set:
                template[fk] = "string | null"
                custom_out[fk] = fields[fk]

    # Inject 1-2 absent negative keys that MUST resolve to null (anti-hallucination training!)
    existing_norm = {_norm_token(k) for k in list(fields.keys()) + list(template.keys())}
    neg_pool = [nk for nk in _NEGATIVE_DISTRACTOR_KEYS if _norm_token(nk) not in existing_norm]
    if neg_pool:
        for nk in rng.sample(neg_pool, k=min(len(neg_pool), rng.choice([1, 2]))):
            template[nk] = "string | null"
            custom_out[nk] = None

    if items:
        # 50% compact matrix mode `{"columns": [...], "rows": [[...]]}`, 50% custom row-dict list
        all_cols: list[str] = []
        for row in items:
            if isinstance(row, dict):
                for ck in row.keys():
                    if ck not in all_cols:
                        all_cols.append(ck)
        if all_cols:
            if rng.random() < 0.55 and len(items) >= 2:
                template["table"] = {"columns": ["string"], "rows": [["string"]]}
                matrix_rows = [[str(row.get(c, "")) for c in all_cols] for row in items if isinstance(row, dict)]
                custom_out["table"] = {"columns": all_cols, "rows": matrix_rows}
            else:
                template["items"] = [{c: "string" for c in all_cols}]
                custom_out["items"] = [
                    {c: str(row[c]) for c in all_cols if c in row}
                    for row in items
                    if isinstance(row, dict)
                ]

    if notes and not fields and not items:
        n_key = rng.choice(["lines", "transcribed_lines", "notes"])
        template[n_key] = ["string"]
        custom_out[n_key] = list(notes)

    if not custom_out:
        return None
    return build_custom_schema_prompt(template), custom_out


def build_spatial_grounded_view(
    image: Any,
    target_8key: dict[str, Any],
    answer_boxes: list[tuple[str, list[list[float]]]],
) -> tuple[str, dict[str, Any]] | None:
    """Build a `[y1, x1, y2, x2]` (`0..1000` normalized) spatially grounded key-value view (`Identify, Locate, Link`)."""
    if not answer_boxes or not target_8key.get("fields"):
        return None
    w, h = image.size
    if w <= 1 or h <= 1:
        return None
    box_map = dict(answer_boxes)
    grounded_fields: dict[str, Any] = {}
    for k, val in target_8key["fields"].items():
        bxs = box_map.get(k)
        if not bxs:
            continue
        x1 = min(b[0] for b in bxs)
        y1 = min(b[1] for b in bxs)
        x2 = max(b[2] for b in bxs)
        y2 = max(b[3] for b in bxs)
        nb = [
            max(0, min(1000, int(round(1000.0 * y1 / h)))),
            max(0, min(1000, int(round(1000.0 * x1 / w)))),
            max(0, min(1000, int(round(1000.0 * y2 / h)))),
            max(0, min(1000, int(round(1000.0 * x2 / w)))),
        ]
        grounded_fields[k] = {"value": val, "bbox_2d": nb}
    if not grounded_fields:
        return None
    prompt = (
        "You are a spatially grounded document key-value extraction engine.\n"
        "Extract all filled key-value pairs from this form image with their 2D answer bounding boxes "
        "normalized to [0, 1000] in [ymin, xmin, ymax, xmax] format.\n"
        'Return ONLY valid JSON: {"title": string|null, "grounded_fields": {label: {"value": string, "bbox_2d": [ymin, xmin, ymax, xmax]}}}.'
    )
    return prompt, {"title": target_8key.get("title"), "grounded_fields": grounded_fields}


# ---------------------------------------------------------------------------
# Multi-Page Document Composer (2-Page Stitched & Multi-Image Support)
# ---------------------------------------------------------------------------
def compose_multipage_stitched_invoice(
    rec1: dict[str, Any],
    rec2: dict[str, Any],
    max_pixels: int = 2_580_480,
) -> dict[str, Any] | None:
    """Compose a realistic 2-page business document scan (Page 1 + Page 2 vertically stitched with page gap)."""
    from PIL import Image, ImageDraw

    t1, t2 = rec1["target"], rec2["target"]
    items1 = t1.get("line_items") or []
    items2 = t2.get("line_items") or []
    if not items1 and not items2:
        return None

    im1 = rec1["image"].convert("RGB")
    im2 = rec2["image"].convert("RGB")
    target_w = min(max(im1.size[0], im2.size[0]), 1240)
    h1 = max(1, int(round(im1.size[1] * (target_w / max(1, im1.size[0])))))
    h2 = max(1, int(round(im2.size[1] * (target_w / max(1, im2.size[0])))))
    r1 = im1.resize((target_w, h1), resample=getattr(Image, "LANCZOS", Image.BICUBIC))
    r2 = im2.resize((target_w, h2), resample=getattr(Image, "LANCZOS", Image.BICUBIC))

    gap = 20
    canvas = Image.new("RGB", (target_w, h1 + gap + h2), (225, 228, 232))
    canvas.paste(r1, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(0, h1 + gap // 2), (target_w, h1 + gap // 2)], fill=(180, 184, 190), width=2)
    canvas.paste(r2, (0, h1 + gap))

    merged = empty_schema(
        document_type=t1.get("document_type", "invoice"),
        writing_style=t1.get("writing_style", "printed"),
        title=t1.get("title") or t2.get("title"),
    )
    for k, v in (t1.get("fields") or {}).items():
        merged["fields"][k] = v
    for k, v in (t2.get("fields") or {}).items():
        out_k = k if k not in merged["fields"] or merged["fields"][k] == v else f"{k} (Page 2)"
        merged["fields"][out_k] = v
    merged["line_items"] = list(items1) + list(items2)
    merged["signatures"] = list(dict.fromkeys((t1.get("signatures") or []) + (t2.get("signatures") or [])))

    return {
        "image": prepare_image_v5(canvas, max_pixels=max_pixels),
        "target": merged,
        "source": "multipage_document",
        "benchmark_group": "v5_capabilities",
    }


# ---------------------------------------------------------------------------
# Stage-2A Hard-Negative OCR/HTR & Blank-Form Preference Pair Generator
# ---------------------------------------------------------------------------
_OCR_CHAR_CONFUSIONS = (
    ("0", "O"),
    ("1", "l"),
    ("5", "6"),
    ("8", "3"),
    ("IBC", "138"),
    ("letter", "better"),
    ("Tunnel", "funnel"),
    ("disc", "dise"),
    ("N/A", "/A"),
)


def generate_hard_negative_json(
    gold: dict[str, Any],
    rng: random.Random,
    stage1_pred_raw: str | None = None,
) -> str | None:
    """Create a plausible hard-negative JSON string `y_rejected` for DPO alignment.

    Prioritizes genuine on-policy Stage-1 SFT mistakes (`0.15 <= exact_f1 < 0.96`), falling back
    to realistic OCR digit transpositions, language-prior handwriting auto-corrections, or
    FUNSD-style blank-prompt hallucinations.
    """
    if stage1_pred_raw:
        _, parsed = parse_json_output(stage1_pred_raw)
        if parsed is not None:
            m = compute_record_metrics(parsed, gold)
            if 0.15 <= m["exact_f1"] < 0.96:
                return json.dumps(parsed, ensure_ascii=False)

    neg = json.loads(json.dumps(gold))
    mutated = False

    # 1. Handwriting: simulate LLM language-prior auto-correction or line merge
    notes = neg.get("handwritten_notes") or []
    if notes:
        if len(notes) >= 3 and rng.random() < 0.45:
            i = rng.randint(0, len(notes) - 2)
            notes[i] = f"{notes[i]} {notes[i + 1]}"
            notes.pop(i + 1)
            mutated = True
        else:
            idx = rng.randrange(len(notes))
            orig = notes[idx]
            for src, dst in _OCR_CHAR_CONFUSIONS:
                if src in orig:
                    notes[idx] = orig.replace(src, dst, 1)
                    mutated = True
                    break
            if not mutated and len(orig) >= 6:
                # Drop or swap one internal character
                pos = rng.randint(1, len(orig) - 2)
                notes[idx] = orig[:pos] + orig[pos + 1 :]
                mutated = True

    # 2. Scanned Forms: simulate blank-slot sub-label hallucination (`"Name": "First"`, `"Telephone": "FAX#:"`)
    fields = neg.get("fields")
    if not mutated and isinstance(fields, dict) and fields:
        if neg.get("document_type") == "scanned_form" and rng.random() < 0.55:
            fake_pairs = [
                ("Name", "First"),
                ("Telephone", "FAX#:"),
                ("Signature", "Date"),
                ("Account", "{STATE}"),
            ]
            fk, fv = rng.choice(fake_pairs)
            if fk not in fields:
                fields[fk] = fv
                mutated = True
        if not mutated:
            for fk, fv in list(fields.items()):
                digits = [i for i, ch in enumerate(fv) if ch.isdigit()]
                if len(digits) >= 2:
                    d1, d2 = digits[-2], digits[-1]
                    chars = list(fv)
                    if chars[d1] != chars[d2]:
                        chars[d1], chars[d2] = chars[d2], chars[d1]
                    else:
                        chars[d2] = str((int(chars[d2]) + 1) % 10)
                    fields[fk] = "".join(chars)
                    mutated = True
                    break

    # 3. Tables / Line items: transpose cell digits or drop a row
    items = neg.get("line_items")
    if not mutated and isinstance(items, list) and items:
        if len(items) >= 3 and rng.random() < 0.4:
            items.pop(rng.randrange(len(items)))
            mutated = True
        else:
            row = items[rng.randrange(len(items))]
            if isinstance(row, dict) and row:
                ck = rng.choice(list(row.keys()))
                val = str(row[ck])
                if any(ch.isdigit() for ch in val):
                    row[ck] = re.sub(r"\d", lambda m: str((int(m.group(0)) + 2) % 10), val, count=1)
                else:
                    row[ck] = val[:-1] if len(val) > 2 else val + "?"
                mutated = True

    if not mutated:
        return None
    neg_str = json.dumps(neg, ensure_ascii=False)
    if neg_str == json.dumps(gold, ensure_ascii=False):
        return None
    return neg_str


# ---------------------------------------------------------------------------
# Stage-2B Multi-GRPO Independent Group Z-Normalized + olmOCR-2 Unit-Test Rewards
# ---------------------------------------------------------------------------
def reward_olmocr_unit_tests(
    completions: list[Any],
    gold_json: list[str],
    **kwargs: Any,
) -> list[float]:
    """Binary visual unit-test suite inspired by `olmOCR 2` (arXiv:2510.19817).

    Checks 4 crisp deterministic structural invariants against ground truth:
      1. Exact schema & zero empty-string placeholder bloat (`""` or `"{STATE}"`).
      2. Exact table column-header set match when `line_items` is non-empty.
      3. Exact row/line count match (`line_items` and `handwritten_notes`).
      4. Zero hallucinated numbers (every 3+ digit number in prediction exists in gold).
    """
    scores: list[float] = []
    for comp, g_str in zip(completions, gold_json):
        text = _extract_completion_text(comp)
        is_strict, parsed = parse_json_output(text)
        if not is_strict or parsed is None:
            scores.append(-1.0)
            continue
        gold = json.loads(g_str) if isinstance(g_str, str) else g_str
        passed = 0
        total_tests = 4

        # Test 1: Strict schema + zero empty/template-placeholder values in fields
        fields = parsed.get("fields") if isinstance(parsed.get("fields"), dict) else {}
        has_junk = any(
            not _clean_str(v) or _clean_str(v) in ("{STATE}", "First", "FAX#:")
            for k, v in fields.items()
            if k not in (gold.get("fields") or {})
        )
        if set(parsed.keys()) == set(REQUIRED_TOP_LEVEL_KEYS) and not has_junk:
            passed += 1

        # Test 2: Exact table column header set match
        g_items = gold.get("line_items") or []
        p_items = parsed.get("line_items") if isinstance(parsed.get("line_items"), list) else []
        g_cols = {_norm_token(k) for r in g_items if isinstance(r, dict) for k in r.keys()}
        p_cols = {_norm_token(k) for r in p_items if isinstance(r, dict) for k in r.keys()}
        if g_cols == p_cols:
            passed += 1

        # Test 3: Exact item/note count match
        g_notes = gold.get("handwritten_notes") or []
        p_notes = parsed.get("handwritten_notes") if isinstance(parsed.get("handwritten_notes"), list) else []
        if len(g_items) == len(p_items) and len(g_notes) == len(p_notes):
            passed += 1

        # Test 4: Zero hallucinated multi-digit numbers
        g_nums = set(_extract_numeric_id_tokens(gold).keys())
        p_nums = set(_extract_numeric_id_tokens(parsed).keys())
        if p_nums.issubset(g_nums):
            passed += 1

        scores.append(round(-0.5 + 1.5 * (passed / total_tests), 4))
    return scores


def make_v5_multigrpo_reward_fn(num_generations: int = 6):
    """Create a Multi-GRPO (arXiv:2512.00743) independent per-reward group-normalized reward function.

    Computes all 9 verifiable rewards (8 continuous + olmOCR-2 unit-test suite) and z-normalizes
    each active reward *independently within each rollout group of size G*, zeroing out any
    component with near-zero group std so constant/saturated rewards never hijack policy gradients.
    """
    component_specs = [
        (0.12, reward_json_schema),
        (0.28, reward_extraction_f1),
        (0.14, reward_exact_numbers),
        (0.10, reward_table_completeness),
        (0.06, reward_arithmetic_consistency),
        (0.05, reward_no_column_duplication),
        (0.10, reward_verbatim_preservation),
        (0.05, reward_conciseness_and_line_fidelity),
        (0.10, reward_olmocr_unit_tests),
    ]

    def reward_v5_multigrpo(completions: list[Any], gold_json: list[str], **kwargs: Any) -> list[float]:
        n = len(completions)
        if n == 0:
            return []
        raw_vecs = [fn(completions=completions, gold_json=gold_json, **kwargs) for _, fn in component_specs]
        weights = [w for w, _ in component_specs]

        g = num_generations if (num_generations > 1 and n % num_generations == 0) else n
        out = [0.0] * n

        for start in range(0, n, g):
            end = start + g
            for comp_idx, w in enumerate(weights):
                seg = raw_vecs[comp_idx][start:end]
                mean_v = sum(seg) / len(seg)
                var_v = sum((x - mean_v) ** 2 for x in seg) / len(seg)
                std_v = math.sqrt(var_v)
                if std_v > 1e-4:
                    for offset, x in enumerate(seg):
                        z = max(-2.5, min(2.5, (x - mean_v) / std_v))
                        out[start + offset] += w * z
            # Add gentle raw F1 + unit-test baseline so logging tracks absolute progress cleanly
            for offset in range(end - start):
                base_progress = 0.5 * raw_vecs[1][start + offset] + 0.5 * raw_vecs[8][start + offset]
                out[start + offset] = round(out[start + offset] + 0.35 * base_progress, 4)
        return out

    return reward_v5_multigrpo


def evaluate_custom_schema_sroie(
    preds_raw: list[str],
    sroie_gts: list[dict[str, str]],
) -> dict[str, Any]:
    """Evaluate v5 in Dynamic Custom-Schema Mode directly on SROIE's 4-field template (`company, address, date, total`)."""
    field_names = ("company", "address", "date", "total")
    exact_hits = {k: 0 for k in field_names}
    soft_sums = {k: 0.0 for k in field_names}
    counts = {k: 0 for k in field_names}
    strict_ok = 0

    for raw, gt in zip(preds_raw, sroie_gts):
        is_strict, parsed = parse_json_output(raw)
        if is_strict and isinstance(parsed, dict) and set(parsed.keys()) == set(field_names):
            strict_ok += 1
        p_dict = parsed if isinstance(parsed, dict) else {}
        for k in field_names:
            g_val = _clean_str(gt.get(k))
            if not g_val:
                continue
            counts[k] += 1
            p_val = _clean_str(p_dict.get(k))
            if not p_val:
                continue
            if k == "total":
                g_num = re.sub(r"[^0-9.]", "", g_val)
                p_num = re.sub(r"[^0-9.]", "", p_val)
                if g_num and (p_num == g_num or p_num.lstrip("0") == g_num.lstrip("0")):
                    exact_hits[k] += 1
                    soft_sums[k] += 1.0
                else:
                    soft_sums[k] += SequenceMatcher(None, g_num, p_num).ratio()
            else:
                gn, pn = _norm_token(g_val), _norm_token(p_val)
                if gn == pn:
                    exact_hits[k] += 1
                    soft_sums[k] += 1.0
                else:
                    sim = SequenceMatcher(None, gn, pn).ratio()
                    if gn in pn and len(gn) >= 6:
                        sim = max(sim, len(gn) / max(1, len(pn)))
                    soft_sums[k] += sim

    tot = sum(counts.values())
    return {
        "n_samples": len(sroie_gts),
        "strict_json_rate": round(strict_ok / max(1, len(sroie_gts)), 4),
        "overall_exact_acc": round(sum(exact_hits.values()) / max(1, tot), 4),
        "overall_soft_acc": round(sum(soft_sums.values()) / max(1, tot), 4),
        "exact_by_field": {k: round(exact_hits[k] / max(1, counts[k]), 4) for k in field_names},
        "soft_by_field": {k: round(soft_sums[k] / max(1, counts[k]), 4) for k in field_names},
    }


def needs_verification_recheck(raw_text: str) -> bool:
    """Detect whether single-pass greedy output has broken JSON or failed deterministic math reconciliation."""
    is_strict, parsed = parse_json_output(raw_text)
    if not is_strict or parsed is None:
        return True
    if set(parsed.keys()) != set(REQUIRED_TOP_LEVEL_KEYS):
        return True
    # Trigger verification if invoice/receipt arithmetic fails reconciliation (`score < 0`)
    if _score_arithmetic_dict(parsed) < 0.0:
        return True
    return False
