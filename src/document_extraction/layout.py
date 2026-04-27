"""Layout analysis for structured document understanding.

Analyzes the spatial arrangement of text blocks to identify document
regions (headers, tables, key-value pairs, paragraphs) and their
hierarchical relationships. Uses geometric heuristics and reading
order detection to structure raw OCR output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.document_extraction.ocr import BoundingBox, TextBlock


class RegionType(Enum):
    """Types of document regions."""

    HEADER = "header"
    KEY_VALUE = "key_value"
    TABLE = "table"
    PARAGRAPH = "paragraph"
    LIST = "list"
    FOOTER = "footer"


@dataclass
class KeyValuePair:
    """A detected key-value pair in the document.

    Attributes:
        key: Field label.
        value: Field value.
        confidence: Detection confidence.
        bbox: Bounding box covering both key and value.
    """

    key: str
    value: str
    confidence: float = 1.0
    bbox: BoundingBox | None = None


@dataclass
class TableCell:
    """A cell in a detected table.

    Attributes:
        text: Cell content.
        row: Row index.
        col: Column index.
        bbox: Cell bounding box.
    """

    text: str
    row: int
    col: int
    bbox: BoundingBox | None = None


@dataclass
class DocumentRegion:
    """A semantically meaningful region of a document.

    Attributes:
        region_type: Type of this region.
        blocks: Text blocks in this region.
        bbox: Bounding box of the entire region.
        content: Extracted structured content.
        page: Page number.
    """

    region_type: RegionType
    blocks: list[TextBlock] = field(default_factory=list)
    bbox: BoundingBox | None = None
    content: Any = None
    page: int = 0

    @property
    def text(self) -> str:
        """Concatenated text of all blocks in this region."""
        return " ".join(b.text for b in self.blocks)


@dataclass
class LayoutResult:
    """Complete layout analysis result.

    Attributes:
        regions: Detected document regions.
        reading_order: Block indices in reading order.
        key_values: Extracted key-value pairs.
        tables: Detected tables as lists of rows.
    """

    regions: list[DocumentRegion] = field(default_factory=list)
    reading_order: list[int] = field(default_factory=list)
    key_values: list[KeyValuePair] = field(default_factory=list)
    tables: list[list[list[str]]] = field(default_factory=list)


class LayoutAnalyzer:
    """Analyzes document layout to identify structure and reading order.

    Uses spatial heuristics to classify text blocks into headers,
    key-value pairs, tables, and paragraphs. Determines reading
    order based on top-to-bottom, left-to-right scanning.
    """

    def __init__(
        self,
        header_y_threshold: float = 0.15,
        footer_y_threshold: float = 0.85,
        kv_separator_pattern: str = r"[:=]\s*",
    ) -> None:
        self.header_y_threshold = header_y_threshold
        self.footer_y_threshold = footer_y_threshold
        self._kv_pattern = kv_separator_pattern

    def analyze(self, blocks: list[TextBlock], page_height: float = 800.0) -> LayoutResult:
        """Analyze layout of text blocks.

        Args:
            blocks: OCR text blocks with bounding boxes.
            page_height: Total page height for relative positioning.

        Returns:
            LayoutResult with classified regions and extracted structure.
        """
        if not blocks:
            return LayoutResult()

        ordered = self._determine_reading_order(blocks)
        regions: list[DocumentRegion] = []
        key_values: list[KeyValuePair] = []

        for idx in ordered:
            block = blocks[idx]
            rel_y = block.bbox.y0 / max(page_height, 1)

            if rel_y < self.header_y_threshold:
                regions.append(DocumentRegion(
                    region_type=RegionType.HEADER, blocks=[block],
                    bbox=block.bbox, page=block.page,
                ))
            elif rel_y > self.footer_y_threshold:
                regions.append(DocumentRegion(
                    region_type=RegionType.FOOTER, blocks=[block],
                    bbox=block.bbox, page=block.page,
                ))
            else:
                kv = self._try_extract_kv(block)
                if kv:
                    key_values.append(kv)
                    regions.append(DocumentRegion(
                        region_type=RegionType.KEY_VALUE, blocks=[block],
                        bbox=block.bbox, content=kv, page=block.page,
                    ))
                elif self._looks_like_list_item(block.text):
                    regions.append(DocumentRegion(
                        region_type=RegionType.LIST, blocks=[block],
                        bbox=block.bbox, page=block.page,
                    ))
                else:
                    regions.append(DocumentRegion(
                        region_type=RegionType.PARAGRAPH, blocks=[block],
                        bbox=block.bbox, page=block.page,
                    ))

        return LayoutResult(
            regions=regions,
            reading_order=ordered,
            key_values=key_values,
        )

    def _determine_reading_order(self, blocks: list[TextBlock]) -> list[int]:
        """Sort blocks into reading order (top-to-bottom, left-to-right).

        Args:
            blocks: Text blocks to sort.

        Returns:
            List of block indices in reading order.
        """
        indexed = list(enumerate(blocks))
        indexed.sort(key=lambda ib: (ib[1].page, ib[1].bbox.y0, ib[1].bbox.x0))
        return [i for i, _ in indexed]

    def _try_extract_kv(self, block: TextBlock) -> KeyValuePair | None:
        """Try to extract a key-value pair from a text block.

        Args:
            block: Text block to analyze.

        Returns:
            KeyValuePair if detected, None otherwise.
        """
        import re
        text = block.text.strip()
        match = re.match(r"^(.+?)\s*[:=]\s*(.+)$", text)
        if match:
            key = match.group(1).strip()
            value = match.group(2).strip()
            if len(key) < 50 and len(value) > 0:
                return KeyValuePair(
                    key=key, value=value,
                    confidence=block.confidence, bbox=block.bbox,
                )
        return None

    @staticmethod
    def _looks_like_list_item(text: str) -> bool:
        """Check if text looks like a list item.

        Args:
            text: Text to check.

        Returns:
            True if the text starts with a list marker.
        """
        import re
        return bool(re.match(r"^\s*[-•*]\s+|^\s*\d+[.)]\s+", text))

    def merge_adjacent_regions(
        self, regions: list[DocumentRegion], y_tolerance: float = 5.0,
    ) -> list[DocumentRegion]:
        """Merge vertically adjacent regions of the same type.

        Args:
            regions: Regions to merge.
            y_tolerance: Maximum vertical gap for merging.

        Returns:
            Merged region list.
        """
        if not regions:
            return []

        merged: list[DocumentRegion] = [regions[0]]
        for region in regions[1:]:
            prev = merged[-1]
            if (region.region_type == prev.region_type
                    and region.page == prev.page
                    and prev.bbox and region.bbox
                    and abs(region.bbox.y0 - prev.bbox.y1) < y_tolerance):
                prev.blocks.extend(region.blocks)
                prev.bbox = BoundingBox(
                    min(prev.bbox.x0, region.bbox.x0),
                    prev.bbox.y0,
                    max(prev.bbox.x1, region.bbox.x1),
                    region.bbox.y1,
                )
            else:
                merged.append(region)
        return merged


if __name__ == "__main__":
    print("=== Layout Analyzer Demo ===\n")

    blocks = [
        TextBlock("INVOICE #INV-2024-001", BoundingBox(10, 10, 300, 40), 0.95, block_type="header"),
        TextBlock("Date: 2024-03-15", BoundingBox(10, 60, 200, 80), 0.92),
        TextBlock("Vendor: Acme Corp", BoundingBox(10, 90, 250, 110), 0.94),
        TextBlock("Item: Widget A  Qty: 10  Price: $125.00", BoundingBox(10, 140, 450, 160), 0.90),
        TextBlock("Total: $1,250.00", BoundingBox(10, 180, 200, 200), 0.93),
        TextBlock("- Net 30 payment terms", BoundingBox(10, 220, 300, 240), 0.91),
        TextBlock("Due: 2024-04-15", BoundingBox(10, 250, 200, 270), 0.92),
        TextBlock("Page 1 of 1", BoundingBox(10, 750, 150, 770), 0.95),
    ]

    analyzer = LayoutAnalyzer()
    result = analyzer.analyze(blocks)

    print(f"Regions found: {len(result.regions)}")
    for region in result.regions:
        print(f"  [{region.region_type.value:10s}] {region.text[:60]}")

    print(f"\nKey-value pairs: {len(result.key_values)}")
    for kv in result.key_values:
        print(f"  {kv.key}: {kv.value} (conf={kv.confidence:.2f})")

    print(f"\nReading order: {result.reading_order}")
