"""OCR pipeline for document text extraction.

Provides a unified interface for extracting text from images and PDFs.
Supports multiple backends: Tesseract OCR for images and pdfplumber
for native PDFs. Includes confidence scoring and bounding box extraction
for downstream layout analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class DocumentType(Enum):
    """Supported document types."""

    PDF = "pdf"
    IMAGE = "image"
    TEXT = "text"


@dataclass
class BoundingBox:
    """Axis-aligned bounding box for a text region.

    Attributes:
        x0: Left edge coordinate.
        y0: Top edge coordinate.
        x1: Right edge coordinate.
        y1: Bottom edge coordinate.
    """

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        """Box width."""
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        """Box height."""
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        """Box area."""
        return self.width * self.height

    def overlaps(self, other: BoundingBox) -> bool:
        """Check if this box overlaps with another.

        Args:
            other: Another bounding box.

        Returns:
            True if the boxes overlap.
        """
        return not (self.x1 < other.x0 or other.x1 < self.x0 or
                    self.y1 < other.y0 or other.y1 < self.y0)


@dataclass
class TextBlock:
    """A block of text with position and confidence.

    Attributes:
        text: Extracted text content.
        bbox: Bounding box on the page.
        confidence: OCR confidence score (0-1).
        page: Page number (0-indexed).
        block_type: Type of block (paragraph, header, table_cell).
    """

    text: str
    bbox: BoundingBox
    confidence: float = 1.0
    page: int = 0
    block_type: str = "paragraph"


@dataclass
class OCRResult:
    """Complete OCR result for a document.

    Attributes:
        blocks: Extracted text blocks with positions.
        full_text: Concatenated text from all blocks.
        page_count: Number of pages processed.
        avg_confidence: Average OCR confidence.
        doc_type: Detected document type.
    """

    blocks: list[TextBlock] = field(default_factory=list)
    full_text: str = ""
    page_count: int = 1
    avg_confidence: float = 1.0
    doc_type: DocumentType = DocumentType.TEXT

    def blocks_on_page(self, page: int) -> list[TextBlock]:
        """Get blocks on a specific page.

        Args:
            page: Page number (0-indexed).

        Returns:
            List of text blocks on that page.
        """
        return [b for b in self.blocks if b.page == page]


class OCRPipeline:
    """Unified OCR pipeline supporting multiple document formats.

    Detects document type and routes to the appropriate extraction
    backend. Falls back to simulated extraction for demo purposes
    when OCR libraries are not available.
    """

    def __init__(self, use_gpu: bool = False) -> None:
        self.use_gpu = use_gpu
        self._tesseract_available = self._check_tesseract()
        self._pdfplumber_available = self._check_pdfplumber()

    @staticmethod
    def _check_tesseract() -> bool:
        """Check if Tesseract OCR is available."""
        try:
            import pytesseract  # noqa: F401
            return True
        except ImportError:
            return False

    @staticmethod
    def _check_pdfplumber() -> bool:
        """Check if pdfplumber is available."""
        try:
            import pdfplumber  # noqa: F401
            return True
        except ImportError:
            return False

    def detect_type(self, path: str) -> DocumentType:
        """Detect document type from file extension.

        Args:
            path: File path.

        Returns:
            Detected DocumentType.
        """
        ext = Path(path).suffix.lower()
        if ext == ".pdf":
            return DocumentType.PDF
        if ext in (".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
            return DocumentType.IMAGE
        return DocumentType.TEXT

    def extract(self, path: str) -> OCRResult:
        """Extract text from a document.

        Args:
            path: Path to the document file.

        Returns:
            OCRResult with extracted text blocks.
        """
        doc_type = self.detect_type(path)

        if doc_type == DocumentType.PDF and self._pdfplumber_available:
            return self._extract_pdf(path)
        if doc_type == DocumentType.IMAGE and self._tesseract_available:
            return self._extract_image(path)
        if doc_type == DocumentType.TEXT:
            return self._extract_text(path)

        return self._simulate_extraction(path, doc_type)

    def _extract_pdf(self, path: str) -> OCRResult:
        """Extract text from PDF using pdfplumber."""
        import pdfplumber

        blocks: list[TextBlock] = []
        all_text: list[str] = []
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                all_text.append(text)
                if text:
                    blocks.append(TextBlock(
                        text=text, bbox=BoundingBox(0, 0, page.width, page.height),
                        confidence=0.95, page=page_num,
                    ))
            return OCRResult(
                blocks=blocks, full_text="\n\n".join(all_text),
                page_count=len(pdf.pages), avg_confidence=0.95, doc_type=DocumentType.PDF,
            )

    def _extract_image(self, path: str) -> OCRResult:
        """Extract text from image using Tesseract."""
        import pytesseract
        from PIL import Image

        img = Image.open(path)
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        blocks: list[TextBlock] = []
        for i, text in enumerate(data["text"]):
            if text.strip():
                blocks.append(TextBlock(
                    text=text, bbox=BoundingBox(
                        data["left"][i], data["top"][i],
                        data["left"][i] + data["width"][i], data["top"][i] + data["height"][i]),
                    confidence=data["conf"][i] / 100.0,
                ))
        full_text = pytesseract.image_to_string(img)
        avg_conf = sum(b.confidence for b in blocks) / max(len(blocks), 1)
        return OCRResult(
            blocks=blocks, full_text=full_text, page_count=1,
            avg_confidence=avg_conf, doc_type=DocumentType.IMAGE,
        )

    def _extract_text(self, path: str) -> OCRResult:
        """Read a plain text file.

        Args:
            path: Path to text file.

        Returns:
            OCRResult with the file contents.
        """
        text = Path(path).read_text(encoding="utf-8")
        return OCRResult(
            blocks=[TextBlock(text=text, bbox=BoundingBox(0, 0, 100, 100))],
            full_text=text, page_count=1, avg_confidence=1.0,
            doc_type=DocumentType.TEXT,
        )

    def _simulate_extraction(self, path: str, doc_type: DocumentType) -> OCRResult:
        """Simulate OCR for demo when libraries are unavailable.

        Args:
            path: File path (used for context).
            doc_type: Detected document type.

        Returns:
            OCRResult with simulated content.
        """
        filename = Path(path).stem.lower()
        if "invoice" in filename:
            text = ("INVOICE #INV-2024-001\nDate: 2024-03-15\nVendor: Acme Corp\n"
                    "Item: Widget A  Qty: 10  Price: $125.00\nTotal: $1,250.00\nDue: 2024-04-15")
        elif "contract" in filename:
            text = ("SERVICE AGREEMENT\nParties: Acme Corp and Beta LLC\n"
                    "Effective: January 1, 2024\nTerm: 24 months\nValue: $500,000\n"
                    "Governing Law: State of Delaware")
        else:
            text = f"[Simulated OCR output for {Path(path).name}]\nSample extracted text content."

        blocks = [TextBlock(text=line, bbox=BoundingBox(10, 10 + i * 20, 500, 30 + i * 20),
                            confidence=0.88, block_type="paragraph")
                  for i, line in enumerate(text.split("\n")) if line.strip()]

        return OCRResult(
            blocks=blocks, full_text=text, page_count=1,
            avg_confidence=0.88, doc_type=doc_type,
        )


if __name__ == "__main__":
    print("=== OCR Pipeline Demo ===\n")

    pipeline = OCRPipeline()
    for doc_name in ["invoice.pdf", "contract.pdf", "report.png"]:
        result = pipeline._simulate_extraction(doc_name, pipeline.detect_type(doc_name))
        print(f"{doc_name}: {len(result.blocks)} blocks, conf={result.avg_confidence:.2f}")
        print(f"  {result.full_text[:80]}...\n")

    box1, box2 = BoundingBox(0, 0, 100, 50), BoundingBox(50, 25, 150, 75)
    print(f"Overlap test: {box1.overlaps(box2)}")
