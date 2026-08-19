"""Local structural signals for selective PDF page vision enrichment."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

import fitz

STRUCTURAL_SELECTOR_VERSION = "structural-visual-v1"

STRUCTURAL_THRESHOLDS = {
    "large_image_coverage": 0.30,
    "table_min_words": 15,
    "diagram_min_drawings": 12,
    "diagram_min_blocks": 6,
    "diagram_short_block_ratio": 0.45,
    "code_line_density": 0.30,
    "code_min_lines": 4,
    "code_diagram_image_coverage": 0.08,
    "code_diagram_min_drawings": 6,
    "flow_min_blocks": 8,
    "flow_short_block_ratio": 0.60,
    "high_confidence_score": 0.72,
}

_ARROW_PATTERN = re.compile(r"(?:-{1,2}>|=>|→|⇒|⇢|➜|➔|⟶|ïƒ°)")
_CODE_PATTERN = re.compile(
    r"(?:"
    r"^\s{2,}\S|"
    r"\b(?:def|class|for|while|if|else|return|import|from|model|"
    r"compile|Conv2D|Dense|Flatten|MaxPooling2D)\b|"
    r"[()[\]{}]=?|==|!=|<=|>=|:\s*$|"
    r"\.\w+\s*\("
    r")",
    flags=re.IGNORECASE,
)


def _area(rect: fitz.Rect) -> float:
    return max(rect.width, 0.0) * max(rect.height, 0.0)


def _ratio(rect: fitz.Rect, page_rect: fitz.Rect) -> float:
    page_area = _area(page_rect)
    return _area(rect & page_rect) / page_area if page_area else 0.0


def _union_area_ratio(
    rectangles: Iterable[fitz.Rect],
    page_rect: fitz.Rect,
) -> float:
    """Calculate exact rectangle-union coverage with a small sweep."""
    clipped = [
        rect & page_rect
        for rect in rectangles
        if not (rect & page_rect).is_empty
    ]
    if not clipped or not _area(page_rect):
        return 0.0
    x_values = sorted({value for rect in clipped for value in (rect.x0, rect.x1)})
    covered = 0.0
    for left, right in zip(x_values, x_values[1:], strict=False):
        if right <= left:
            continue
        intervals = sorted(
            (rect.y0, rect.y1)
            for rect in clipped
            if rect.x0 < right and rect.x1 > left
        )
        if not intervals:
            continue
        start, end = intervals[0]
        height = 0.0
        for next_start, next_end in intervals[1:]:
            if next_start > end:
                height += end - start
                start, end = next_start, next_end
            else:
                end = max(end, next_end)
        height += end - start
        covered += (right - left) * height
    return min(covered / _area(page_rect), 1.0)


def repeated_image_xrefs(document: fitz.Document) -> Counter[int]:
    """Count image XREF page occurrences for template/logo suppression."""
    counts: Counter[int] = Counter()
    for page in document:
        counts.update({image[0] for image in page.get_images(full=True)})
    return counts


def _image_features(
    page: fitz.Page,
    repeated_xrefs: Counter[int],
    document_page_count: int,
) -> dict[str, Any]:
    page_rect = page.rect
    meaningful_rectangles: list[fitz.Rect] = []
    decorative_rectangles: list[fitz.Rect] = []
    all_rectangles: list[fitz.Rect] = []
    image_xrefs = []
    repeat_cutoff = max(3, int(document_page_count * 0.25))
    seen_rectangles = set()
    for image in page.get_images(full=True):
        xref = image[0]
        image_xrefs.append(xref)
        try:
            rectangles = page.get_image_rects(xref)
        except ValueError:
            rectangles = []
        for rectangle in rectangles:
            rect = rectangle & page_rect
            key = tuple(round(value, 3) for value in rect)
            if rect.is_empty or key in seen_rectangles:
                continue
            seen_rectangles.add(key)
            all_rectangles.append(rect)
            area_ratio = _ratio(rect, page_rect)
            at_vertical_edge = (
                rect.y1 <= page_rect.height * 0.15
                or rect.y0 >= page_rect.height * 0.88
            )
            repeated_template = (
                repeated_xrefs[xref] >= repeat_cutoff
                and at_vertical_edge
                and area_ratio <= 0.05
            )
            tiny_edge_asset = at_vertical_edge and area_ratio <= 0.012
            if repeated_template or tiny_edge_asset:
                decorative_rectangles.append(rect)
                continue
            if (
                area_ratio >= 0.02
                and rect.width >= page_rect.width * 0.12
                and rect.height >= page_rect.height * 0.08
            ):
                meaningful_rectangles.append(rect)
            else:
                decorative_rectangles.append(rect)
    return {
        "image_xref_count": len(set(image_xrefs)),
        "image_placement_count": len(all_rectangles),
        "meaningful_image_count": len(meaningful_rectangles),
        "decorative_image_count": len(decorative_rectangles),
        "all_image_area_coverage": round(
            _union_area_ratio(all_rectangles, page_rect), 6
        ),
        "meaningful_image_area_coverage": round(
            _union_area_ratio(meaningful_rectangles, page_rect), 6
        ),
        "decorative_image_area_coverage": round(
            _union_area_ratio(decorative_rectangles, page_rect), 6
        ),
    }


def _text_features(page: fitz.Page) -> dict[str, Any]:
    page_rect = page.rect
    raw_text = page.get_text("text")
    words = page.get_text("words")
    dictionary = page.get_text("dict")
    text_blocks = [
        block for block in dictionary["blocks"] if block.get("type") == 0
    ]
    spans = [
        span
        for block in text_blocks
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text", "").strip()
    ]
    lines = [
        "".join(span.get("text", "") for span in line.get("spans", [])).rstrip()
        for block in text_blocks
        for line in block.get("lines", [])
    ]
    nonempty_lines = [line for line in lines if line.strip()]
    core_blocks = []
    for block in text_blocks:
        rect = fitz.Rect(block["bbox"])
        if rect.y1 <= page_rect.height * 0.12:
            continue
        if rect.y0 >= page_rect.height * 0.90:
            continue
        core_blocks.append(block)
    block_word_counts = [
        len(
            [
                word
                for word in words
                if fitz.Rect(word[:4]).intersects(fitz.Rect(block["bbox"]))
            ]
        )
        for block in core_blocks
    ]
    short_count = sum(count <= 5 for count in block_word_counts)
    short_ratio = short_count / len(core_blocks) if core_blocks else 0.0
    y_order = [fitz.Rect(block["bbox"]).y0 for block in core_blocks]
    reading_order_inversions = sum(
        current + 4 < previous
        for previous, current in zip(y_order, y_order[1:], strict=False)
    )
    positioned_label_count = sum(
        1 <= count <= 4 for count in block_word_counts
    )
    code_like_count = sum(bool(_CODE_PATTERN.search(line)) for line in nonempty_lines)
    arrow_count = len(_ARROW_PATTERN.findall(raw_text))
    return {
        "native_character_count": len(raw_text),
        "native_non_whitespace_character_count": len(
            re.sub(r"\s+", "", raw_text)
        ),
        "native_word_count": len(words),
        "text_block_count": len(text_blocks),
        "core_text_block_count": len(core_blocks),
        "span_count": len(spans),
        "line_count": len(nonempty_lines),
        "short_text_block_count": short_count,
        "short_text_block_ratio": round(short_ratio, 6),
        "positioned_label_count": positioned_label_count,
        "reading_order_inversions": reading_order_inversions,
        "code_like_line_count": code_like_count,
        "code_like_line_density": round(
            code_like_count / len(nonempty_lines) if nonempty_lines else 0.0,
            6,
        ),
        "arrow_text_marker_count": arrow_count,
        "extraction_whitespace_ratio": round(
            (
                1
                - len(re.sub(r"\s+", "", raw_text)) / len(raw_text)
                if raw_text
                else 0.0
            ),
            6,
        ),
    }


def _drawing_features(page: fitz.Page) -> dict[str, Any]:
    page_rect = page.rect
    drawings = page.get_drawings()
    meaningful = []
    rectangle_items = 0
    line_items = 0
    curve_items = 0
    for drawing in drawings:
        rect = fitz.Rect(drawing["rect"]) & page_rect
        ratio = _ratio(rect, page_rect)
        for item in drawing.get("items", []):
            if item[0] in {"re", "qu"}:
                rectangle_items += 1
            elif item[0] == "l":
                line_items += 1
            elif item[0] == "c":
                curve_items += 1
        if ratio >= 0.85:
            continue
        if rect.width < 4 or rect.height < 4:
            continue
        if ratio >= 0.0003:
            meaningful.append(rect)
    return {
        "vector_drawing_count": len(drawings),
        "meaningful_vector_drawing_count": len(meaningful),
        "drawing_rectangle_item_count": rectangle_items,
        "drawing_line_item_count": line_items,
        "drawing_curve_item_count": curve_items,
        "meaningful_drawing_area_coverage": round(
            _union_area_ratio(meaningful, page_rect), 6
        ),
    }


def _table_features(page: fitz.Page) -> dict[str, Any]:
    try:
        tables = page.find_tables(strategy="lines_strict").tables
    except (AttributeError, RuntimeError, ValueError):
        return {
            "table_detection_supported": False,
            "detected_table_count": 0,
            "detected_table_cell_count": 0,
        }
    return {
        "table_detection_supported": True,
        "detected_table_count": len(tables),
        "detected_table_cell_count": sum(
            table.row_count * table.col_count for table in tables
        ),
    }


def structural_visual_decision(
    features: dict[str, Any],
) -> dict[str, Any]:
    """Return deterministic reasons for structure-dependent native-text pages."""
    thresholds = STRUCTURAL_THRESHOLDS
    rules = []
    image_coverage = features["meaningful_image_area_coverage"]
    drawings = features["meaningful_vector_drawing_count"]
    blocks = features["core_text_block_count"]
    short_ratio = features["short_text_block_ratio"]
    code_density = features["code_like_line_density"]
    boxes_and_lines = (
        features["drawing_rectangle_item_count"]
        + features["drawing_line_item_count"]
    )

    if (
        features["meaningful_image_count"] >= 1
        and image_coverage >= thresholds["large_image_coverage"]
    ):
        rules.append("large_meaningful_image")
    if (
        features["detected_table_count"] >= 1
        and features["native_word_count"] >= thresholds["table_min_words"]
    ):
        rules.append("detected_table")
    if (
        drawings >= thresholds["diagram_min_drawings"]
        and blocks >= thresholds["diagram_min_blocks"]
        and short_ratio >= thresholds["diagram_short_block_ratio"]
    ):
        rules.append("fragmented_vector_diagram")
    if (
        code_density >= thresholds["code_line_density"]
        and features["code_like_line_count"] >= thresholds["code_min_lines"]
        and (
            image_coverage >= thresholds["code_diagram_image_coverage"]
            or drawings >= thresholds["code_diagram_min_drawings"]
        )
    ):
        rules.append("code_and_architecture")
    if (
        blocks >= thresholds["flow_min_blocks"]
        and short_ratio >= thresholds["flow_short_block_ratio"]
        and (
            features["arrow_text_marker_count"] >= 1
            or boxes_and_lines >= 8
        )
    ):
        rules.append("fragmented_flow_layout")

    components = {
        "image": min(image_coverage / thresholds["large_image_coverage"], 1.0),
        "table": min(features["detected_table_count"], 1),
        "drawings": min(drawings / thresholds["diagram_min_drawings"], 1.0),
        "fragmentation": min(
            short_ratio / thresholds["flow_short_block_ratio"], 1.0
        ),
        "code": min(code_density / thresholds["code_line_density"], 1.0),
        "flow": min(
            (
                features["arrow_text_marker_count"]
                + min(boxes_and_lines / 8, 1)
                + min(features["reading_order_inversions"] / 2, 1)
            )
            / 3,
            1.0,
        ),
    }
    rule_scores = []
    if "large_meaningful_image" in rules:
        rule_scores.append(
            0.55
            + min(image_coverage, 0.35)
            + min(features["meaningful_image_count"] * 0.02, 0.08)
        )
    if "detected_table" in rules:
        rule_scores.append(0.84 + min(features["detected_table_count"], 3) * 0.03)
    if "fragmented_vector_diagram" in rules:
        rule_scores.append(
            0.58 + 0.18 * components["drawings"] + 0.16 * components["fragmentation"]
        )
    if "code_and_architecture" in rules:
        rule_scores.append(0.62 + 0.18 * components["code"] + 0.12 * components["image"])
    if "fragmented_flow_layout" in rules:
        rule_scores.append(
            0.56 + 0.18 * components["fragmentation"] + 0.14 * components["flow"]
        )
    score = round(min(max(rule_scores, default=0.0), 1.0), 6)
    selected = bool(rules) and score >= thresholds["high_confidence_score"]
    return {
        "selected": selected,
        "selection_reason": "structural_visual" if selected else None,
        "structural_score": score,
        "triggered_rules": rules,
        "score_components": {key: round(value, 6) for key, value in components.items()},
        "selector_version": STRUCTURAL_SELECTOR_VERSION,
    }


def analyze_page_structure(
    *,
    page: fitz.Page,
    repeated_xrefs: Counter[int],
    document_page_count: int,
) -> dict[str, Any]:
    features = {
        **_text_features(page),
        **_image_features(page, repeated_xrefs, document_page_count),
        **_drawing_features(page),
        **_table_features(page),
    }
    features["spatial_fragmentation_score"] = round(
        min(
            (
                min(features["core_text_block_count"] / 12, 1)
                + features["short_text_block_ratio"]
                + min(features["reading_order_inversions"] / 3, 1)
            )
            / 3,
            1.0,
        ),
        6,
    )
    return {**features, **structural_visual_decision(features)}


def select_page_for_vision(
    *,
    features: dict[str, Any],
    extraction_status: str,
    existing_selection_reasons: list[str] | None = None,
    already_visually_enriched: bool = False,
) -> dict[str, Any]:
    """Combine existing selector reasons with the new structural decision."""
    existing = set(existing_selection_reasons or [])
    if extraction_status == "empty":
        existing.add("empty_native_text")
    elif extraction_status == "low_text":
        existing.add("low_native_text")
    decision = structural_visual_decision(features)
    reasons = set(existing)
    if decision["selected"]:
        reasons.add("structural_visual")
    new_structural = (
        decision["selected"]
        and "structural_visual" not in existing
        and not already_visually_enriched
    )
    return {
        **decision,
        "selected": bool(reasons),
        "selection_reasons": sorted(reasons),
        "already_visually_enriched": already_visually_enriched,
        "new_structural_candidate": new_structural,
        "process_eligible": new_structural,
    }
