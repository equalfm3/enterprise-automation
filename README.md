# Enterprise Workflow Automation with AI

AI-powered enterprise tools: natural language to SQL, document extraction (invoices, contracts), workflow orchestration agent, and email classification/routing. Built with LLMs and traditional ML.

## What This Covers

- NL-to-SQL: natural language query → SQL generation → execution
- Document extraction: OCR + layout-aware extraction from invoices/contracts
- Workflow agent: multi-step task orchestration with approval gates
- Email classification: intent detection and routing
- Structured output with JSON schema validation

## Structure

```
├── src/
│   ├── nl2sql/
│   │   ├── schema_linker.py   # Schema-aware prompt building
│   │   ├── generator.py       # SQL generation from NL
│   │   ├── executor.py        # Safe SQL execution
│   │   └── evaluator.py       # Execution accuracy metrics
│   ├── document_extraction/
│   │   ├── ocr.py             # OCR pipeline
│   │   ├── layout.py          # Layout analysis
│   │   └── extractor.py       # Field extraction
│   ├── workflow/
│   │   ├── orchestrator.py    # Workflow orchestration engine
│   │   ├── steps.py           # Step definitions
│   │   └── approvals.py       # Human-in-the-loop gates
│   ├── email/
│   │   ├── classifier.py      # Intent classification
│   │   └── router.py          # Routing logic
│   └── utils/
│       └── llm_client.py      # LLM abstraction
├── data/
│   ├── sample_db.sql          # Sample database schema
│   └── sample_docs/           # Sample invoices/contracts
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
python -m src.nl2sql.generator --query "Show me top 10 customers by revenue"
python -m src.document_extraction.extractor --input data/sample_docs/invoice.pdf
```
