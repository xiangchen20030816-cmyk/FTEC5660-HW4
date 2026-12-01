## Homework 4 solution

### 1. Pipeline

```mermaid
flowchart TD
    A[HTML Financial Documents] --> B[HTML Parsing and Table Extraction]
    B --> C[table_to_text]
    C --> D[chunk_document]
    D --> E[Chunks with Metadata]
    E --> F[BM25 Index]
    E --> G[Metadata Index]

    H[User Question] --> I[parse_query]
    I --> J[Metadata Filtering]
    F --> K[BM25 Candidate Retrieval]
    G --> J
    J --> K
    K --> L[LLM Evidence Selection and Answerability Check]
    L -->|Sufficient Evidence| M[Up to Five Original Chunks]
    L -->|Insufficient Evidence| N[Empty List]
    M --> O[Fixed Answer Generator]
    N --> P[NOT FOUND]
    O --> Q[Final Answer]
```

The system first parses HTML financial documents and converts tables into structured text while preserving the relationships between row labels, column headers, and values. Each document is then divided into chunks with metadata, including its source, company, fiscal year, and document type. BM25 is used to build a lexical retrieval index, while metadata indexes support efficient filtering.

For each question, `parse_query()` identifies the target companies, fiscal year, and document type. Metadata filtering removes irrelevant documents, and BM25 ranks the remaining candidates. For comparison questions, candidates are retrieved separately for each company to ensure that evidence from all target companies is considered. Finally, an LLM-based evidence selection and answerability check selects up to five original chunks or returns an empty list when the available evidence is insufficient. The selected chunks are passed to the provided answer generator.

### 2. Ablation Study

Three configurations were evaluated on the public test set to examine the effects of metadata-aware retrieval and LLM-based evidence selection.

- **B0 — Naive Baseline:** Uses BeautifulSoup's `get_text()`, the default `RecursiveCharacterTextSplitter()`, required metadata, and BM25 top-5 retrieval over the entire corpus. It does not use query parsing or abstention.
- **V1 — Metadata-aware Retrieval:** Adds query parsing, metadata filtering, and per-company retrieval for comparison questions. The same B0 chunks and BM25 index are retained.
- **V2 — LLM Evidence Check:** Adds LLM-based evidence selection and answerability checking to V1. It selects up to five evidence chunks and rejects questions when the required evidence is insufficient.

#### Experimental Results

The public test set contains 60 questions, including 46 answerable questions and 14 unanswerable questions.

| Metric | B0 | V1 | V2 |
|---|---:|---:|---:|
| Valid Retrieval (Task 2.1) | 100.0% | 100.0% | 100.0% |
| Task 2.1 Score | 5.00/5 | 5.00/5 | 5.00/5 |
| Recall@5 | 28.3% | 39.1% | 43.5% |
| Task 2.3 Score | 0.00/15 | 0.00/15 | 0.00/15 |
| Kept | 100.0% | 100.0% | 100.0% |
| Rejected | 0.0% | 71.4% | 100.0% |
| Task 3 Score | 0.00/10 | 7.14/10 | 10.00/10 |

#### Analysis

**B0 to V1: Metadata-aware Retrieval**

Compared with B0, V1 increased Recall@5 from 28.3% to 39.1%, an improvement of 10.9 percentage points. The number of successful retrievals increased from 13 to 18 out of 46 answerable questions.

V1 recovered five additional questions, including four table questions and one fact question. This indicates that identifying target companies, fiscal years, and document types before ranking candidates helps reduce irrelevant retrieval results. Per-company retrieval also helps ensure that comparison questions receive evidence from both companies.

V1 also improved the rejection rate from 0% to 71.4%. This demonstrates the value of using query information and document metadata to identify questions that cannot be answered from the corpus.

**V1 to V2: LLM-based Evidence Check**

Adding LLM-based evidence selection further increased Recall@5 from 39.1% to 43.5%, an improvement of 4.3 percentage points. The number of successful retrievals increased from 18 to 20.

V2 recovered two additional comparison questions, q013 and q037. More importantly, the rejection rate increased from 71.4% to 100%, while all answerable questions continued to receive non-empty retrieval results.

This suggests that the evidence check is particularly useful for identifying unsupported questions and selecting relevant evidence from the BM25 candidate pool.

**Overall Findings**

The experiments show that metadata-aware retrieval and LLM-based evidence checking contribute to different aspects of the RAG system. Metadata filtering improves the retrieval process by narrowing the search space, while the LLM evidence check improves the system's ability to distinguish supported questions from unsupported ones.

However, Recall@5 remained below 50% in all three ablation configurations. The ablation results therefore also highlight the importance of document representation and chunking. The final system uses structured table-to-text conversion and improved document chunking, which provide more complete and better-organized evidence.

### 3. Error Analysis

In V2, 20 out of 46 answerable questions achieved a retrieval hit, while 26 were missed. The errors were concentrated in table and comparison questions.

| Question Category | Answerable Questions | V2 Hits | V2 Misses | Recall@5 |
|---|---:|---:|---:|---:|
| Fact | 12 | 12 | 0 | 100.0% |
| Table | 22 | 6 | 16 | 27.3% |
| Comparison | 12 | 2 | 10 | 16.7% |
| **Total** | **46** | **20** | **26** | **43.5%** |

The results reveal two main difficulties:

1. **Table questions:** Most retrieval misses occurred in questions requiring specific financial figures, such as segment revenue, inventories, borrowing, and balance-sheet items. These questions require retrieving the exact figure together with its corresponding year or reporting period.

2. **Comparison questions:** Most comparison questions remained difficult even after metadata filtering and LLM evidence selection. Retrieving documents associated with both companies does not necessarily guarantee that the selected chunks contain the exact evidence needed for the comparison.

V2 returned one or two chunks for each of its 26 missed questions. The available retrieval records identify the selected source documents but do not contain the full candidate pool, so it is not possible to determine whether each error originated from BM25 candidate ranking or the subsequent LLM selection step.

Despite these retrieval misses, V2 correctly handled answerability: all 46 answerable questions received non-empty retrieval results, and all 14 unanswerable questions were rejected. There were no false rejections or false acceptances on the public test set.

### 4. Final System Validation

The final implementation uses the structured `table_to_text()` and improved `chunk_document()` functions. On the public test set, it generated 865 chunks from 40 documents and achieved the following results:

| Metric | Final System |
|---|---:|
| Task 1.1 Table to Text | 100.0% |
| Task 1.2 Chunk Document | 100.0% |
| Task 2.1 Valid Retrieval | 100.0% |
| Task 2.2 Query Parsing | 100.0% |
| Task 2.3 Retrieval Recall@5 | 100.0% |
| Task 3 Abstention | 100.0% |
| Task 4 Answer Accuracy | 100.0% |
| **Estimated Total** | **75.00/75** |

The final system results are reported separately from the ablation study because the final implementation uses improved document parsing and chunking, whereas all ablation variants share the same B0 document representation.

Overall, the results demonstrate that structured document processing, metadata-aware retrieval, and LLM-based evidence checking can work together to build an accurate financial question-answering system.

# Task 6: Reflection

If such a world really exists ten years from now, I believe our lives and work could change significantly for the better. AI agents may take over many tasks that currently require a great deal of time and effort, allowing people to enjoy more free time and a better quality of life. When basic material needs and productivity become less important concerns, people may begin to pay more attention to emotional and spiritual fulfillment.

In such a world, I think we will care more about people themselves, rather than the wealth they create or the tasks they can complete. A person's value should not simply be measured by their productivity or professional achievements. Instead, their personality, creativity, experiences, and relationships may become much more important.

For example, in esports, people generally dislike players using AI cheats. What we want to see is the players' actual abilities, the effort they have put into improving themselves, and their dedication to their dreams. Similarly, when reading novels, what attracts us is the author's imagination and unique way of thinking, rather than something generated through repetitive copying. Even if AI can produce technically perfect results, the human effort and creativity behind an achievement still have their own value. Sometimes, the process is just as meaningful as the result.

This also reminds me of the context window of a large language model. A model's output is influenced by the context around it. In a similar way, people are also shaped by the people they meet, the experiences they have, and the environment in which they grow. Perhaps in the future, we will pay more attention to developing ourselves as individuals: maintaining physical health, exploring our creativity, building meaningful relationships, and developing our own personalities and values. These are things that make each person unique.

Of course, we have not reached that kind of society yet. In the world we live in today, financial security and professional achievements still matter. Therefore, some of my current ambitions would remain important, especially building a stable financial foundation. However, I also want to continue exploring the world and improving myself in different ways. I want to travel to different places, learn more advanced knowledge, read more books, watch interesting videos, and even improve my gaming skills. I do not think every activity needs to have a practical purpose or lead to a professional achievement. As long as it helps me grow, brings me happiness, or makes my life more interesting, it is worth doing.

If I had to decide what I would still be willing to struggle for in a world where AI could do almost everything, I would choose the experiences and achievements that I genuinely care about. I would still want to learn difficult things, challenge myself, create something original, and pursue personal interests. Even if an AI could achieve a better result more easily, experiencing the process myself would still mean something to me.

Ultimately, I hope to become someone who is not defined only by what I can produce or achieve, but also by how I think, how I treat others, and how I experience the world. Perhaps the most important thing to start doing differently tomorrow is to spend less time measuring my life only through productivity and achievements, and more time exploring what genuinely interests me. After all, if technology can increasingly take care of what we need to do, we should have more opportunities to focus on what we actually want to do and who we want to become.