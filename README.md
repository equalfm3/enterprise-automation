# Enterprise Workflow Automation with AI

AI-powered enterprise automation combining natural language to SQL, document extraction (invoices, contracts), workflow orchestration with approval gates, and email intent classification — built with LLMs and traditional ML for end-to-end business process automation.

## Theory & Background

### The Problem: Manual Enterprise Workflows

Enterprise operations are drowning in repetitive, document-heavy processes. An accounts payable team manually reads invoices, keys data into systems, routes approvals through email chains, and answers ad-hoc data questions by writing SQL. Each step introduces latency, errors, and cost. The core insight behind enterprise automation is that these workflows share a common structure: **unstructured input → structured extraction → decision routing → action execution**. By automating each stage with the right AI technique, we can build pipelines that handle the full lifecycle.

### Natural Language to SQL

The NL-to-SQL pipeline translates business questions into executable database queries. The challenge isn't just generating syntactically correct SQL — it's grounding the query in the actual database schema so the generated SQL references real tables and columns.

The pipeline works in three stages: **schema linking** identifies which tables and columns are relevant to the question, **prompt construction** builds a schema-aware context for the LLM, and **post-processing** validates the output for safety and correctness.

```mermaid
flowchart TD
    A[Natural Language Query] --> B[Schema Linker]
    B --> C{Relevant Tables & Columns}
    C --> D[Schema-Aware Prompt Builder]
    D --> E[LLM Generation]
    E --> F[SQL Post-Processor]
    F --> G{Validation}
    G -->|Valid SELECT/WITH| H[Safe Executor]
    G -->|Dangerous Keywords| I[Reject]
    G -->|Syntax Error| J[Retry/Fallback]
    H --> K[Query Results]
```

Schema linking uses token overlap and fuzzy matching to score how well each table and column name matches the query. Given a query $q$ with tokens $\{t_1, \ldots, t_n\}$ and a column name $c$ with tokens $\{c_1, \ldots, c_m\}$, the relevance score is:

```math
\text{score}(q, c) = \frac{|\{t_i : t_i \in \{c_1, \ldots, c_m\}\}|}{m} + \beta \cdot \mathbb{1}[\text{fuzzy}(q, c) > \tau]
```

where $\beta$ is a bonus for fuzzy matches and $\tau$ is the similarity threshold. Tables are ranked by the sum of their column scores, and the top-$k$ tables form the prompt context.

### Document Extraction Pipeline

Document extraction turns unstructured PDFs and images into structured JSON. The pipeline chains three stages: OCR extracts raw text with bounding boxes, layout analysis identifies regions (headers, tables, key-value pairs), and field extraction uses either LLM-based or regex-based methods to pull specific fields.

```mermaid
sequenceDiagram
    participant Doc as Document (PDF/Image)
    participant OCR as OCR Pipeline
    participant Layout as Layout Analyzer
    participant Cls as Document Classifier
    participant LLM as LLM Extractor
    participant Val as Schema Validator

    Doc->>OCR: Raw bytes
    OCR->>OCR: Text block extraction
    OCR->>Layout: Text blocks + bounding boxes
    Layout->>Layout: Region classification
    Layout->>Cls: Full text
    Cls->>Cls: Keyword scoring
    Cls-->>LLM: Category + schema
    LLM->>LLM: Field extraction prompt
    LLM->>Val: Extracted fields JSON
    Val->>Val: Pydantic validation
    Val-->>Doc: ExtractionResult
```

Document classification uses weighted keyword matching. For each category $k$ with keyword set $K_k$, the confidence is:

```math
P(k \mid \text{doc}) = \frac{\sum_{w \in K_k} \mathbb{1}[w \in \text{doc}]}{\max(|K_k| \cdot 0.5, \; 1)}
```

The system supports invoices (vendor, amounts, line items), contracts (parties, terms, governing law), and receipts, with Pydantic schema validation ensuring extracted fields match expected types.

### Workflow Orchestration

The orchestrator executes directed acyclic graphs of business steps with conditional branching, approval gates, and execution tracing. Each workflow is a sequence of steps that can read from and write to a shared context, enabling data flow between stages.

```mermaid
stateDiagram-v2
    [*] --> Created
    Created --> Running: execute()
    Running --> Running: step completed
    Running --> Paused: approval rejected
    Running --> Failed: step error
    Running --> Completed: all steps done
    Paused --> Running: approval granted
    Failed --> [*]
    Completed --> [*]
```

The approval gate system supports configurable policies (single approver, majority, unanimous) and auto-approval for demo/testing modes. Each step runs with retry logic, and the full execution trace is recorded as a sequence of timestamped events for auditability.

### Email Classification

The email classifier uses a two-stage approach: fast keyword scoring for common patterns, with LLM fallback for ambiguous cases. Each intent category (billing, support, sales, complaint, etc.) has a weighted keyword list. The classifier computes a normalized score across all intents and falls back to LLM classification when confidence drops below a threshold $\tau$.

```mermaid
gantt
    title Email Processing Pipeline
    dateFormat X
    axisFormat %s

    section Classification
        Keyword Scoring       :0, 2
        Confidence Check      :2, 3
        LLM Fallback (if needed) :3, 6

    section Routing
        Priority Assignment   :6, 7
        Queue Selection       :7, 8
        Agent Notification    :8, 9

    section Response
        Template Selection    :9, 10
        Auto-Reply Draft      :10, 12
```

### Tradeoffs and Alternatives

**NL-to-SQL**: We use schema linking + LLM generation rather than fine-tuned seq2seq models (like T5-SQL). The LLM approach is more flexible across schemas but requires careful prompt engineering and safety validation. Fine-tuned models achieve higher accuracy on fixed schemas but need retraining when the schema changes.

**Document extraction**: The OCR → layout → LLM pipeline trades latency for flexibility. A pure vision-language model (like LayoutLM) could process documents end-to-end with lower latency, but requires training data for each document type. Our approach works zero-shot on new document formats.

**Workflow engine**: We use a simple sequential executor rather than a full DAG scheduler (like Airflow). This keeps the codebase small and understandable while supporting the most common enterprise patterns. For complex parallel workflows, a production system would need a proper DAG engine with dependency resolution.

### Key References

- Zhong et al., "Seq2SQL: Generating Structured Queries from Natural Language" (2017) — [arXiv](https://arxiv.org/abs/1709.00103)
- Yu et al., "Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing" (2018) — [arXiv](https://arxiv.org/abs/1809.08887)
- Xu et al., "LayoutLM: Pre-training of Text and Layout for Document AI" (2020) — [arXiv](https://arxiv.org/abs/1912.13318)

## Real-World Applications

Enterprise automation directly reduces the manual labor behind back-office operations. These tools handle the repetitive document processing, data querying, and routing tasks that consume thousands of staff-hours per year in mid-to-large organizations.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Finance & Accounting | Automated invoice processing and payment routing | 70-80% reduction in manual data entry, faster payment cycles |
| Legal | Contract field extraction and clause analysis | Hours of review compressed to minutes per document |
| Customer Service | Email intent classification and auto-routing | Faster response times, consistent SLA adherence |
| Business Intelligence | Natural language database queries for non-technical staff | Self-service analytics without SQL knowledge |
| Operations | Multi-step approval workflows with audit trails | Reduced bottlenecks, full compliance traceability |

## Project Structure

```
enterprise-automation/
├── src/
│   ├── __init__.py
│   ├── nl2sql/
│   │   ├── __init__.py
│   │   ├── schema_linker.py       # Schema-aware prompt building
│   │   ├── generator.py           # SQL generation from NL
│   │   ├── executor.py            # Safe SQL execution
│   │   └── evaluator.py           # Execution accuracy metrics
│   ├── document_extraction/
│   │   ├── __init__.py
│   │   ├── ocr.py                 # OCR pipeline
│   │   ├── layout.py              # Layout analysis
│   │   └── extractor.py           # Field extraction
│   ├── workflow/
│   │   ├── __init__.py
│   │   ├── orchestrator.py        # Workflow orchestration engine
│   │   ├── steps.py               # Step definitions
│   │   └── approvals.py           # Human-in-the-loop gates
│   ├── email/
│   │   ├── __init__.py
│   │   ├── classifier.py          # Intent classification
│   │   └── router.py              # Routing logic
│   └── utils/
│       ├── __init__.py
│       └── llm_client.py          # LLM abstraction
├── data/
│   ├── sample_db.sql              # Sample database schema
│   └── sample_docs/
│       ├── invoice.txt            # Sample invoice
│       └── contract.txt           # Sample contract
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Generate SQL from natural language
python -m src.nl2sql.generator --query "Show me top 10 customers by revenue"

# Extract fields from a document
python -m src.document_extraction.extractor --input data/sample_docs/invoice.txt

# Run the workflow orchestrator demo
python -m src.workflow.orchestrator

# Classify emails by intent
python -m src.email.classifier
```

## Implementation Details

### What makes this non-trivial

- **Schema linking with fuzzy matching**: The NL-to-SQL pipeline doesn't just dump the full schema into the prompt. It scores each table and column against the query using token overlap and fuzzy matching, then selects only the relevant subset. This keeps prompts focused and reduces hallucinated table references.

- **Safety-first SQL validation**: Generated SQL passes through a post-processor that rejects dangerous keywords (DROP, DELETE, ALTER), validates parenthesis balance, and ensures only SELECT/WITH queries execute. This is critical for any system that runs LLM-generated code against a real database.

- **Two-stage email classification**: Keyword scoring handles the 80% of emails with clear intent signals in under a millisecond. The LLM fallback only fires for ambiguous cases, keeping average latency low while maintaining accuracy on edge cases.

- **Workflow execution tracing**: Every step, approval decision, and state transition is recorded as a timestamped event. This creates a full audit trail that satisfies compliance requirements for financial and legal workflows.

- **Document extraction fallback chain**: When LLM extraction fails (network error, malformed response), the system falls back to regex-based key-value pair extraction. This ensures the pipeline degrades gracefully rather than failing completely.
