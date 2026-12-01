## Homework 4 solution

### Ablation study

The B0 baseline follows the assignment: BeautifulSoup `get_text()`, default `RecursiveCharacterTextSplitter`, required metadata, lower-cased whitespace BM25 over the whole corpus, no query parsing, and no abstention. V1 adds query parsing with metadata filtering and per-company retrieval. V2 adds one LLM evidence-selection and answerability-check step to V1. All variants share the same B0 chunks and BM25 index so that the retrieval changes are isolated.

| Variant | Change from previous row | Valid retrieval | Task 2.1 | Recall@5 | Task 2.3 | Kept | Rejected | Task 3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | Naive baseline | 100.0% | 5.00/5 | 28.3% | 0.00/15 | 100.0% | 0.0% | 0.00/10 |
| V1 | Add query parsing + metadata-aware per-company retrieval | 100.0% | 5.00/5 | 39.1% | 0.00/15 | 100.0% | 71.4% | 7.14/10 |
| V2 | Add LLM evidence selection and answerability check | 100.0% | 5.00/5 | 43.5% | 0.00/15 | 100.0% | 100.0% | 10.00/10 |

### Pipeline

```mermaid
flowchart TD
 A[HTML reports] --> B[table_to_text and chunk_document]
 B --> C[Chunks with source, company, year and document type]
 C --> D[BM25 index and metadata index]
 E[Question] --> F[parse_query]
 F --> G[Metadata filtering]
 G --> H[BM25 candidate retrieval]
 H --> I[LLM evidence selection and answerability check]
 I -->|Sufficient evidence| J[Up to five original chunks]
 I -->|Insufficient evidence| K[Empty list]
 J --> L[Fixed generator]
 K --> M[NOT_FOUND]
```

The final retriever uses metadata to avoid confusing similarly named companies and fiscal years, BM25 to retrieve lexical candidates, and one LLM call to select evidence and reject questions whose required facts are not supported. The generator receives only original chunks created by `chunk_document`.

### Analysis

Compared with B0, V1 adds query parsing and metadata-aware per-company retrieval. Recall@5 increased by 10.9%. Task 3 changed from 0.00/10 to 7.14/10 (+7.14 points).
Compared with V1, V2 adds LLM evidence selection and an answerability check. Recall@5 increased by 4.3%. Task 3 changed from 7.14/10 to 10.00/10 (+2.86 points). Kept changed from 100.0% to 100.0%, and rejected changed from 71.4% to 100.0%.
Review ablation_details.csv for individual questions where a variant gained or lost evidence. The public set is small, so conclusions should be based on these measured results rather than assumed improvements.

### Error analysis (V2)

Answerable questions missed by the evidence check: 26.
- `q003`: Which company had more employees at 31 December 2024: Northgate Payments or Northgate Robotics? (retrieved: doc_028.html, doc_039.html)
- `q004`: Which company had the higher net income in FY2024: Kestrel Semiconductor or Halcyon Freight? (retrieved: doc_005.html, doc_008.html)
- `q012`: How much long-term borrowing did Northgate Robotics report at 31 December 2024, in USD millions? (retrieved: doc_028.html)
- `q016`: What was Corvane Pharma's gross profit in FY2024, in USD millions? (retrieved: doc_024.html, doc_031.html)
- `q017`: Which company had more total assets at 31 December 2025: Brightwater Energy or Brightwater Software? (retrieved: doc_020.html, doc_032.html)

Answerable questions incorrectly rejected: 0.
- None on this public test set.

Unanswerable questions incorrectly kept: 0.
- None on this public test set.
