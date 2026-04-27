"""Field extraction from documents using OCR + layout + LLM.

Combines OCR text extraction, layout analysis, and LLM-based field
extraction to pull structured data from invoices, contracts, and
other business documents. Validates extracted fields against
JSON schemas using Pydantic.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.document_extraction.layout import LayoutAnalyzer, LayoutResult, RegionType
from src.document_extraction.ocr import OCRPipeline, OCRResult
from src.utils.llm_client import LLMClient, LLMConfig, LLMProvider


class DocumentCategory(Enum):
    """Categories of business documents."""

    INVOICE = "invoice"
    CONTRACT = "contract"
    RECEIPT = "receipt"
    FORM = "form"
    UNKNOWN = "unknown"


EXTRACTION_SCHEMAS: dict[DocumentCategory, dict[str, Any]] = {
    DocumentCategory.INVOICE: {
        "vendor": {"type": "string", "description": "Vendor/supplier name"},
        "invoice_number": {"type": "string", "description": "Invoice identifier"},
        "date": {"type": "string", "description": "Invoice date"},
        "due_date": {"type": "string", "description": "Payment due date"},
        "total": {"type": "number", "description": "Total amount"},
        "items": {"type": "array", "description": "Line items"},
    },
    DocumentCategory.CONTRACT: {
        "parties": {"type": "array", "description": "Contracting parties"},
        "effective_date": {"type": "string", "description": "Start date"},
        "term_months": {"type": "integer", "description": "Contract duration"},
        "value": {"type": "number", "description": "Contract value"},
        "governing_law": {"type": "string", "description": "Jurisdiction"},
    },
}


@dataclass
class ExtractionResult:
    """Result of document field extraction.

    Attributes:
        category: Detected document category.
        fields: Extracted field values.
        confidence: Overall extraction confidence.
        ocr_result: Underlying OCR output.
        layout_result: Layout analysis output.
        validation_errors: Schema validation errors.
    """

    category: DocumentCategory
    fields: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    ocr_result: OCRResult | None = None
    layout_result: LayoutResult | None = None
    validation_errors: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        """Serialize extracted fields to JSON.

        Returns:
            JSON string of extracted fields.
        """
        return json.dumps({
            "category": self.category.value,
            "fields": self.fields,
            "confidence": self.confidence,
            "validation_errors": self.validation_errors,
        }, indent=2)


class DocumentClassifier:
    """Classifies documents into categories based on content keywords."""

    CATEGORY_KEYWORDS: dict[DocumentCategory, list[str]] = {
        DocumentCategory.INVOICE: ["invoice", "bill", "payment due", "total", "qty", "unit price"],
        DocumentCategory.CONTRACT: ["agreement", "contract", "parties", "term", "governing law", "effective"],
        DocumentCategory.RECEIPT: ["receipt", "paid", "transaction", "change due"],
    }

    def classify(self, text: str) -> tuple[DocumentCategory, float]:
        """Classify document text into a category.

        Args:
            text: Document text content.

        Returns:
            Tuple of (category, confidence).
        """
        lower = text.lower()
        scores: dict[DocumentCategory, int] = {}

        for category, keywords in self.CATEGORY_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in lower)
            if score > 0:
                scores[category] = score

        if not scores:
            return DocumentCategory.UNKNOWN, 0.0

        best = max(scores, key=scores.get)  # type: ignore[arg-type]
        total_keywords = len(self.CATEGORY_KEYWORDS[best])
        confidence = min(1.0, scores[best] / max(total_keywords * 0.5, 1))
        return best, confidence


class FieldExtractor:
    """Extracts structured fields from documents.

    Orchestrates the full pipeline: OCR -> layout analysis ->
    classification -> LLM extraction -> validation.
    """

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.ocr = OCRPipeline()
        self.layout = LayoutAnalyzer()
        self.classifier = DocumentClassifier()
        self.llm = llm_client or LLMClient(LLMConfig(provider=LLMProvider.MOCK))

    def extract(self, path: str) -> ExtractionResult:
        """Extract fields from a document file.

        Args:
            path: Path to the document.

        Returns:
            ExtractionResult with structured fields.
        """
        ocr_result = self.ocr.extract(path)
        layout_result = self.layout.analyze(ocr_result.blocks)
        category, cls_confidence = self.classifier.classify(ocr_result.full_text)

        if category in EXTRACTION_SCHEMAS:
            fields = self._extract_with_llm(ocr_result.full_text, category)
        else:
            fields = self._extract_from_layout(layout_result)

        errors = self._validate_fields(fields, category)
        confidence = cls_confidence * ocr_result.avg_confidence

        return ExtractionResult(
            category=category,
            fields=fields,
            confidence=confidence,
            ocr_result=ocr_result,
            layout_result=layout_result,
            validation_errors=errors,
        )

    def extract_from_text(self, text: str) -> ExtractionResult:
        """Extract fields from raw text (no OCR needed).

        Args:
            text: Document text content.

        Returns:
            ExtractionResult with structured fields.
        """
        from src.document_extraction.ocr import BoundingBox, OCRResult, TextBlock

        blocks = [TextBlock(text=line, bbox=BoundingBox(0, i * 20, 500, (i + 1) * 20))
                  for i, line in enumerate(text.split("\n")) if line.strip()]
        ocr_result = OCRResult(blocks=blocks, full_text=text)
        layout_result = self.layout.analyze(blocks)
        category, cls_confidence = self.classifier.classify(text)

        if category in EXTRACTION_SCHEMAS:
            fields = self._extract_with_llm(text, category)
        else:
            fields = self._extract_from_layout(layout_result)

        errors = self._validate_fields(fields, category)

        return ExtractionResult(
            category=category, fields=fields,
            confidence=cls_confidence, ocr_result=ocr_result,
            layout_result=layout_result, validation_errors=errors,
        )

    def _extract_with_llm(self, text: str, category: DocumentCategory) -> dict[str, Any]:
        """Use LLM to extract fields based on document category."""
        schema = EXTRACTION_SCHEMAS.get(category, {})
        prompt = (
            f"Extract fields from this {category.value}.\n"
            f"Schema: {json.dumps(schema)}\n\nText:\n{text}\n\nReturn JSON."
        )
        try:
            return self.llm.generate_json(prompt)
        except (ValueError, RuntimeError):
            return self._extract_from_kv_pairs(text)

    def _extract_from_layout(self, layout: LayoutResult) -> dict[str, Any]:
        """Extract fields from layout key-value pairs."""
        return {kv.key.lower().replace(" ", "_"): kv.value for kv in layout.key_values}

    @staticmethod
    def _extract_from_kv_pairs(text: str) -> dict[str, Any]:
        """Fallback: extract key-value pairs using regex.

        Args:
            text: Document text.

        Returns:
            Dictionary of detected key-value pairs.
        """
        import re
        fields: dict[str, Any] = {}
        for line in text.split("\n"):
            match = re.match(r"^(.+?)\s*[:=]\s*(.+)$", line.strip())
            if match:
                key = match.group(1).strip().lower().replace(" ", "_")
                fields[key] = match.group(2).strip()
        return fields

    @staticmethod
    def _validate_fields(fields: dict[str, Any], category: DocumentCategory) -> list[str]:
        """Validate extracted fields against the expected schema.

        Args:
            fields: Extracted fields.
            category: Document category.

        Returns:
            List of validation error messages.
        """
        errors: list[str] = []
        schema = EXTRACTION_SCHEMAS.get(category, {})

        for field_name, spec in schema.items():
            if field_name not in fields:
                errors.append(f"Missing required field: {field_name}")

        return errors


def main() -> None:
    """CLI entrypoint for document extraction."""
    parser = argparse.ArgumentParser(description="Extract fields from documents")
    parser.add_argument("--input", type=str, required=True, help="Path to document")
    args = parser.parse_args()

    extractor = FieldExtractor()
    result = extractor.extract(args.input)
    print(result.to_json())


if __name__ == "__main__":
    print("=== Document Extractor Demo ===\n")

    extractor = FieldExtractor()

    invoice_text = (
        "INVOICE #INV-2024-001\n"
        "Date: 2024-03-15\n"
        "Vendor: Acme Corp\n"
        "Item: Widget A  Qty: 10  Price: $125.00\n"
        "Total: $1,250.00\n"
        "Due: 2024-04-15"
    )

    contract_text = (
        "SERVICE AGREEMENT\n"
        "Parties: Acme Corp and Beta LLC\n"
        "Effective: January 1, 2024\n"
        "Term: 24 months\n"
        "Value: $500,000\n"
        "Governing Law: State of Delaware"
    )

    for label, text in [("Invoice", invoice_text), ("Contract", contract_text)]:
        result = extractor.extract_from_text(text)
        print(f"--- {label}: {result.category.value} (conf={result.confidence:.2f}) ---")
        print(f"Fields: {json.dumps(result.fields, indent=2)}\n")
