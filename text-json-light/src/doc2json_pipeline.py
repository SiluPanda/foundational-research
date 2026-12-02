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
    "handwritten, and mixed scanned documents.\n"
    "Extract all structured information from this document image and return "
    "ONLY a single valid JSON object (no markdown fences, no commentary) with "
    "these exact top-level keys:\n"
    '- "document_type": string (e.g., "invoice", "receipt", "kyc_form", '
    '"patient_intake_form", "handwritten_note", "scanned_form")\n'
    '- "writing_style": one of "printed", "handwritten", or "mixed"\n'
    '- "title": string or null (document title / main header)\n'
    '- "fields": object mapping visible field labels (or standard invoice/receipt keys) to string values\n'
    '- "line_items": list of objects for itemized/table rows using consistent keys '
    '("name", "quantity", "unit_price", "net_worth", "vat", "price", "discount") when present; [] if none\n'
    '- "checkboxes": object mapping checkbox group label to list of checked options; {} if none\n'
    '- "signatures": list of signer names or labels found; [] if none\n'
    '- "handwritten_notes": list of handwritten lines, notes, or margin annotations; [] if none'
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
    "qty": "quantity",
    "quantity": "quantity",
    "units": "quantity",
    "unit price": "unit_price",
    "rate": "unit_price",
    "price": "price",
    "amount": "price",
    "total": "price",
    "line total": "price",
    "net": "net_worth",
    "tax": "vat",
    "vat": "vat",
    "discount": "discount",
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


def normalize_bad_scan(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize `hyperbots-inc/synthetic-bad-scans` (degraded printed/mixed scans)."""
    fields_list = sample.get("fields") or []
    any_hw = any(isinstance(f, dict) and f.get("handwritten") for f in fields_list)
    any_pr = any(isinstance(f, dict) and not f.get("handwritten") for f in fields_list)
    style = "mixed" if (any_hw and any_pr) else ("handwritten" if any_hw else "printed")
    return normalize_handwritten_form(sample, default_style=style)


def normalize_table_gridlines(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize `hyperbots-inc/synthetic-table-gridlines` (multi-column tables + fields)."""
    out = normalize_handwritten_form(sample, default_style="printed")
    table = sample.get("table") or {}
    rows = table.get("rows") if isinstance(table, dict) else None
    if isinstance(rows, list) and len(rows) >= 2:
        headers = [_clean_key(h) for h in rows[0]]
        mapped_headers = [
            TABLE_HEADER_MAP.get(h.lower(), h.lower().replace(" ", "_")) or f"col_{i}"
            for i, h in enumerate(headers)
        ]
        for data_row in rows[1:]:
            if not isinstance(data_row, list):
                continue
            item: dict[str, str] = {}
            for col_name, cell in zip(mapped_headers, data_row):
                val = _clean_str(cell)
                if col_name and val:
                    item[col_name] = val
            if item:
                out["line_items"].append(item)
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


def prepare_image(image: Any, max_side: int = 1280) -> Any:
    """Convert image to RGB and cap its longest edge to `max_side` pixels."""
    img = image.convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        img = img.resize(new_size)
    return img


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
    return re.sub(r"[^a-z0-9]+", " ", _clean_str(val).lower()).strip()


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
    """Reward arithmetic reconciliation between line_items and invoice/receipt totals."""
    scores: list[float] = []
    for comp in completions:
        text = _extract_completion_text(comp)
        _, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(0.0)
            continue
        items = parsed.get("line_items") or []
        fields = parsed.get("fields") or {}
        if not isinstance(items, list) or len(items) < 1 or not isinstance(fields, dict):
            scores.append(0.0)
            continue

        item_prices = []
        for row in items:
            if isinstance(row, dict):
                p = _parse_money(row.get("price") or row.get("net_worth"))
                if p is not None and p >= 0:
                    item_prices.append(p)
        if not item_prices:
            scores.append(0.0)
            continue

        item_sum = sum(item_prices)
        candidate_totals = []
        for k, v in fields.items():
            kl = k.lower()
            if any(t in kl for t in ("total", "subtotal", "gross", "net_worth")):
                num = _parse_money(v)
                if num is not None and num > 0:
                    candidate_totals.append(num)
        if not candidate_totals:
            scores.append(0.0)
            continue

        # Check whether sum(line_items) reconciles closely with any extracted subtotal/total
        rel_errs = [abs(item_sum - tot) / max(tot, 1e-6) for tot in candidate_totals]
        best_err = min(rel_errs)
        if best_err <= 0.02:
            scores.append(0.4)
        elif best_err <= 0.15:
            scores.append(0.1)
        else:
            scores.append(-0.15)
    return scores


def reward_no_column_duplication(completions: list[Any], **kwargs: Any) -> list[float]:
    """Penalize repeating identical long values across 3+ distinct keys (fixes multi-column collapse)."""
    scores: list[float] = []
    for comp in completions:
        text = _extract_completion_text(comp)
        _, parsed = parse_json_output(text)
        if parsed is None:
            scores.append(0.0)
            continue
        fields = parsed.get("fields") or {}
        if not isinstance(fields, dict) or len(fields) < 3:
            scores.append(0.2)
            continue
        long_vals = [_norm_token(v) for v in fields.values() if len(_norm_token(v)) >= 25]
        if not long_vals:
            scores.append(0.2)
            continue
        most_common_count = Counter(long_vals).most_common(1)[0][1]
        if most_common_count >= 3:
            scores.append(-0.8)
        elif most_common_count == 2:
            scores.append(-0.2)
        else:
            scores.append(0.2)
    return scores
