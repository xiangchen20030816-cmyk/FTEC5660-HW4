"""Minimal Task 5 ablation study for FTEC5660 Homework 4.

B0: assignment-defined naive BM25 baseline.
V1: B0 + query parsing and metadata filtering/per-company retrieval.
V2: V1 + one LLM evidence-selection/answerability check.

All three variants use the same B0 chunks and the same whitespace-token BM25
index so that each row changes only the retrieval component being tested.
The production hw4.retrieve() can still use the improved chunk_document().
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4


def build_b0_chunks(
    corpus: dict[str, str],
    docs_meta: dict[str, dict]
) -> list[Document]:
    """B0 chunking: BeautifulSoup get_text(), default RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter()
    chunks: list[Document] = []

    for file_name, html in corpus.items():
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text()
        meta = docs_meta[file_name]

        metadata = {
            "source": file_name,
            "company": meta["company"],
            "fiscal_year": int(meta["fiscal_year"]),
            "doc_type": meta["doc_type"],
        }

        for part in splitter.split_text(text):
            chunks.append(Document(page_content=part, metadata=metadata.copy()))

    return chunks


def year_is_covered(doc_year: Any, year: int | None, doc_type: str) -> bool:
    if year is None:
        return True

    try:
        doc_year = int(doc_year)
    except (TypeError, ValueError):
        return False

    if doc_type == "annual_report":
        return doc_year in {year, year + 1}
    if doc_type == "earnings_call":
        return doc_year in {year, year - 1}
    if doc_type == "research_report":
        return doc_year in {year, year - 1, year - 2}
    return False


def metadata_ranked_candidates(
    chunks: list[Document],
    by_company: dict[str, list[int]],
    bm25: BM25Okapi,
    question: str,
    parsed: dict
) -> tuple[list[list[int]], list[float]]:
    """Return BM25-ranked candidate IDs for each requested company."""
    companies = parsed.get("companies") or []
    doc_type = parsed.get("doc_type")
    year = hw4.as_year(parsed.get("fiscal_year"))

    if not companies or doc_type not in hw4.DOC_TYPES:
        return [], []

    tokens = question.lower().split()
    scores = bm25.get_scores(tokens)

    groups = []
    for name in companies:
        key = hw4.company_key(name)
        eligible = []

        for chunk_id in by_company.get(key, []):
            meta = chunks[chunk_id].metadata
            if meta.get("doc_type") != doc_type:
                continue
            if not year_is_covered(meta.get("fiscal_year"), year, doc_type):
                continue
            eligible.append(chunk_id)

        if not eligible:
            return [], []

        eligible.sort(key=lambda i: float(scores[i]), reverse=True)
        groups.append(eligible)

    return groups, [float(s) for s in scores]


def select_top_five(
    groups: list[list[int]],
    scores: list[float]
) -> list[int]:
    """Take at least one chunk per company, then fill remaining slots by BM25."""
    selected = []

    for group in groups:
        if group and group[0] not in selected:
            selected.append(group[0])

    remaining = sorted(
        {
            i
            for group in groups
            for i in group
            if i not in selected
        },
        key=lambda i: scores[i],
        reverse=True,
    )

    for chunk_id in remaining:
        if len(selected) >= hw4.MAX_RETRIEVED:
            break
        selected.append(chunk_id)

    return selected[:hw4.MAX_RETRIEVED]


def retrieve_v1(
    chunks: list[Document],
    by_company: dict[str, list[int]],
    bm25: BM25Okapi,
    question: str,
    parsed: dict
) -> list[Document]:
    """V1: B0 plus query parsing and metadata-aware, per-company BM25 retrieval."""
    groups, scores = metadata_ranked_candidates(
        chunks, by_company, bm25, question, parsed
    )
    if not groups:
        return []

    selected = select_top_five(groups, scores)
    return [chunks[i] for i in selected]


def retrieve_v2(
    chunks: list[Document],
    by_company: dict[str, list[int]],
    bm25: BM25Okapi,
    question: str,
    parsed: dict,
    llm
) -> list[Document]:
    """V2: V1 plus LLM evidence selection and answerability check."""
    groups, scores = metadata_ranked_candidates(
        chunks, by_company, bm25, question, parsed
    )
    if not groups:
        return []

    companies = parsed.get("companies") or []
    candidate_ids = []

    for group in groups:
        candidate_ids.extend(group[:12])

    candidate_ids = list(dict.fromkeys(candidate_ids))
    if not candidate_ids:
        return []

    passages = []
    for number, chunk_id in enumerate(candidate_ids, start=1):
        chunk = chunks[chunk_id]
        meta = chunk.metadata
        passages.append(
            f"[{number}] source={meta.get('source')} | "
            f"company={meta.get('company')} | "
            f"document_year={meta.get('fiscal_year')} | "
            f"doc_type={meta.get('doc_type')}\n"
            f"{chunk.page_content}"
        )

    prompt = f"""Select evidence for this financial-report question.
Do not answer it. Use only the passages below.

Question: {question}
Target companies: {companies}
Requested fiscal year: {parsed.get('fiscal_year')}
Document type: {parsed.get('doc_type')}

A passage is useful only if it directly contains a fact needed to answer the question.
Check company identity and the requested year. For comparisons, evidence for every
target company is required. Do not infer missing facts or use outside knowledge.
If any required fact is not supported, answerable must be false.
Select at most {hw4.MAX_RETRIEVED} passage IDs, best first.

Passages:
{chr(10).join(passages)}

Return only JSON:
{{"answerable": true, "selected_ids": [1, 3]}}
or
{{"answerable": false, "selected_ids": []}}
"""

    decision = None
    for _ in range(2):
        raw = str(llm.invoke(prompt).content).strip()
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            try:
                decision = json.loads(match.group(0))
                break
            except json.JSONDecodeError:
                pass
        prompt += "\nReturn valid JSON only."

    if not isinstance(decision, dict) or decision.get("answerable") is not True:
        return []

    ids = decision.get("selected_ids")
    if not isinstance(ids, list):
        return []

    selected = []
    for number in ids:
        if type(number) is not int or not (1 <= number <= len(candidate_ids)):
            continue
        chunk_id = candidate_ids[number - 1]
        if chunk_id not in selected:
            selected.append(chunk_id)

    selected = selected[:hw4.MAX_RETRIEVED]
    if not selected:
        return []

    selected_companies = {
        hw4.company_key(chunks[i].metadata.get("company", ""))
        for i in selected
    }
    required_companies = {hw4.company_key(c) for c in companies}

    if not required_companies.issubset(selected_companies):
        return []

    return [chunks[i] for i in selected]


def evaluate_variant(
    name: str,
    results: dict[str, list[Document]],
    questions: dict[str, str],
    ground_truth: dict[str, dict],
    valid_chunk_ids: set[int],
) -> dict[str, Any]:
    answerable = [
        qid for qid in questions
        if qid in ground_truth and ground_truth[qid]["evidence"]
    ]
    unanswerable = [
        qid for qid in questions
        if qid in ground_truth and not ground_truth[qid]["evidence"]
    ]

    hits = sum(
        hw4.retrieval_hit(results[qid], ground_truth[qid])
        for qid in answerable
    )
    kept = sum(bool(results[qid]) for qid in answerable) / max(len(answerable), 1)
    rejected = sum(not results[qid] for qid in unanswerable) / max(len(unanswerable), 1)
    recall = hits / max(len(answerable), 1)

    valid_nonempty = sum(
        bool(results[qid])
        and len(results[qid]) <= hw4.MAX_RETRIEVED
        and all(id(chunk) in valid_chunk_ids for chunk in results[qid])
        for qid in answerable
    ) / max(len(answerable), 1)

    task3_points = 10 * max(0.0, kept + rejected - 1.0)
    task23_points = 15 * min(1.0, max(0.0, (recall - 0.5) / 0.4))

    return {
        "variant": name,
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "nonempty_at_most5": valid_nonempty,
        "task2_1_points": 5 * valid_nonempty,
        "recall_at_5": recall,
        "kept": kept,
        "rejected": rejected,
        "task2_3_points": task23_points,
        "task3_points": task3_points,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-folder", default="public_test")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = hw4.load_corpus(folder / "corpus")
    questions = hw4.load_json(folder / "questions.json")
    ground_truth = hw4.load_json(folder / "ground_truth.json")
    docs_meta = hw4.load_json(folder / "docs.json")

    if not all((corpus, questions, ground_truth, docs_meta)):
        raise RuntimeError(
            "Task 5 requires corpus/, questions.json, ground_truth.json and docs.json."
        )

    # Build the exact B0 corpus once. All variants share these chunks and BM25
    # so the retrieval changes can be compared fairly.
    chunks = build_b0_chunks(corpus, docs_meta)
    if not chunks:
        raise RuntimeError("B0 produced no chunks.")

    bm25 = BM25Okapi([chunk.page_content.lower().split() for chunk in chunks])

    by_company: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        key = hw4.company_key(chunk.metadata.get("company", ""))
        by_company.setdefault(key, []).append(i)

    print(f"Documents: {len(corpus)} | B0 chunks: {len(chunks)}")
    print("Parsing questions once for V1/V2...")
    parsed_queries = {}
    for qid, question in questions.items():
        try:
            parsed_queries[qid] = hw4.parse_query(question)
        except Exception as exc:
            print(f"parse_query failed on {qid}: {exc!r}")
            parsed_queries[qid] = {}

    llm = hw4.make_llm(thinking=True, max_tokens=2048)
    valid_chunk_ids = {id(chunk) for chunk in chunks}

    all_results: dict[str, dict[str, list[Document]]] = {
        "B0": {},
        "V1": {},
        "V2": {},
    }

    for qid, question in questions.items():
        # B0: whole-corpus BM25 top-5; no parsing; never abstains.
        query_tokens = question.lower().split()
        scores = bm25.get_scores(query_tokens)
        top_ids = sorted(
            range(len(chunks)),
            key=lambda i: float(scores[i]),
            reverse=True
        )[:hw4.MAX_RETRIEVED]
        all_results["B0"][qid] = [chunks[i] for i in top_ids]

        # V1: add query parsing, metadata filtering and per-company retrieval.
        parsed = parsed_queries[qid]
        all_results["V1"][qid] = retrieve_v1(
            chunks, by_company, bm25, question, parsed
        )

        # V2: add LLM evidence selection/answerability check to V1.
        all_results["V2"][qid] = retrieve_v2(
            chunks, by_company, bm25, question, parsed, llm
        )

        if (len(all_results["V2"]) % 10) == 0:
            print(f"Processed {len(all_results['V2'])}/{len(questions)} questions")

    summaries = []
    details = []

    for variant in ("B0", "V1", "V2"):
        results = all_results[variant]
        summary = evaluate_variant(
            variant, results, questions, ground_truth, valid_chunk_ids
        )
        summaries.append(summary)

        print(
            f"{variant}: Recall@5={summary['recall_at_5']:.1%}, "
            f"kept={summary['kept']:.1%}, rejected={summary['rejected']:.1%}, "
            f"Task 3={summary['task3_points']:.2f}/10"
        )

        for qid, question in questions.items():
            retrieved = results[qid]
            gold = ground_truth[qid]
            is_answerable = bool(gold["evidence"])
            hit = hw4.retrieval_hit(retrieved, gold) if is_answerable else ""

            details.append({
                "variant": variant,
                "id": qid,
                "question": question,
                "retrieved_sources": ";".join(sorted({
                    c.metadata.get("source", "") for c in retrieved
                })),
                "n_chunks": len(retrieved),
                "answerable": is_answerable,
                "retrieval_hit": hit,
            })

    with open("ablation_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    with open("ablation_details.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0].keys()))
        writer.writeheader()
        writer.writerows(details)

    # Generate a report with measured values; no results are hard-coded.
    v1_recall_delta = summaries[1]["recall_at_5"] - summaries[0]["recall_at_5"]
    v1_task3_delta = summaries[1]["task3_points"] - summaries[0]["task3_points"]
    v2_recall_delta = summaries[2]["recall_at_5"] - summaries[1]["recall_at_5"]
    v2_task3_delta = summaries[2]["task3_points"] - summaries[1]["task3_points"]

    def describe_delta(value: float, metric: str) -> str:
        if value > 0.0001:
            direction = "increased"
        elif value < -0.0001:
            direction = "decreased"
        else:
            direction = "did not materially change"
        if direction == "did not materially change":
            return f"{metric} {direction}."
        return f"{metric} {direction} by {abs(value):.1%}."

    analysis_lines = [
        "Compared with B0, V1 adds query parsing and metadata-aware per-company retrieval. "
        + describe_delta(v1_recall_delta, "Recall@5")
        + f" Task 3 changed from {summaries[0]['task3_points']:.2f}/10 "
        + f"to {summaries[1]['task3_points']:.2f}/10 "
        + f"({v1_task3_delta:+.2f} points).",
        "Compared with V1, V2 adds LLM evidence selection and an answerability check. "
        + describe_delta(v2_recall_delta, "Recall@5")
        + f" Task 3 changed from {summaries[1]['task3_points']:.2f}/10 "
        + f"to {summaries[2]['task3_points']:.2f}/10 "
        + f"({v2_task3_delta:+.2f} points)."
        + f" Kept changed from {summaries[1]['kept']:.1%} to {summaries[2]['kept']:.1%}, "
        + f"and rejected changed from {summaries[1]['rejected']:.1%} to {summaries[2]['rejected']:.1%}.",
        "Review ablation_details.csv for individual questions where a variant gained or lost "
        "evidence. The public set is small, so conclusions should be based on these measured "
        "results rather than assumed improvements."
    ]

    # Error analysis for the final ablation variant (V2).
    v2_results = all_results["V2"]
    answerable_misses = [
        qid for qid in questions
        if ground_truth[qid]["evidence"]
        and not hw4.retrieval_hit(v2_results[qid], ground_truth[qid])
    ]
    answerable_false_rejects = [
        qid for qid in questions
        if ground_truth[qid]["evidence"] and not v2_results[qid]
    ]
    unanswerable_false_accepts = [
        qid for qid in questions
        if not ground_truth[qid]["evidence"] and v2_results[qid]
    ]

    def error_bullets(qids: list[str]) -> list[str]:
        if not qids:
            return ["- None on this public test set."]
        lines = []
        for qid in qids[:5]:
            sources = sorted({
                c.metadata.get("source", "") for c in v2_results[qid]
            })
            lines.append(
                f"- `{qid}`: {questions[qid]} "
                f"(retrieved: {', '.join(sources) if sources else '[]'})"
            )
        return lines

    report = [
        "## Homework 4 solution",
        "",
        "### Ablation study",
        "",
        "The B0 baseline follows the assignment: BeautifulSoup `get_text()`, "
        "default `RecursiveCharacterTextSplitter`, required metadata, lower-cased "
        "whitespace BM25 over the whole corpus, no query parsing, and no abstention. "
        "V1 adds query parsing with metadata filtering and per-company retrieval. "
        "V2 adds one LLM evidence-selection and answerability-check step to V1. "
        "All variants share the same B0 chunks and BM25 index so that the retrieval "
        "changes are isolated.",
        "",
        "| Variant | Change from previous row | Valid retrieval | Task 2.1 | Recall@5 | Task 2.3 | Kept | Rejected | Task 3 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| B0 | Naive baseline | {summaries[0]['nonempty_at_most5']:.1%} | "
        f"{summaries[0]['task2_1_points']:.2f}/5 | {summaries[0]['recall_at_5']:.1%} | "
        f"{summaries[0]['task2_3_points']:.2f}/15 | {summaries[0]['kept']:.1%} | "
        f"{summaries[0]['rejected']:.1%} | {summaries[0]['task3_points']:.2f}/10 |",
        f"| V1 | Add query parsing + metadata-aware per-company retrieval | "
        f"{summaries[1]['nonempty_at_most5']:.1%} | {summaries[1]['task2_1_points']:.2f}/5 | "
        f"{summaries[1]['recall_at_5']:.1%} | {summaries[1]['task2_3_points']:.2f}/15 | "
        f"{summaries[1]['kept']:.1%} | {summaries[1]['rejected']:.1%} | "
        f"{summaries[1]['task3_points']:.2f}/10 |",
        f"| V2 | Add LLM evidence selection and answerability check | "
        f"{summaries[2]['nonempty_at_most5']:.1%} | {summaries[2]['task2_1_points']:.2f}/5 | "
        f"{summaries[2]['recall_at_5']:.1%} | {summaries[2]['task2_3_points']:.2f}/15 | "
        f"{summaries[2]['kept']:.1%} | {summaries[2]['rejected']:.1%} | "
        f"{summaries[2]['task3_points']:.2f}/10 |",
        "",
                "### Pipeline",
        "",
        "```mermaid",
        "flowchart TD",
        " A[HTML reports] --> B[table_to_text and chunk_document]",
        " B --> C[Chunks with source, company, year and document type]",
        " C --> D[BM25 index and metadata index]",
        " E[Question] --> F[parse_query]",
        " F --> G[Metadata filtering]",
        " G --> H[BM25 candidate retrieval]",
        " H --> I[LLM evidence selection and answerability check]",
        " I -->|Sufficient evidence| J[Up to five original chunks]",
        " I -->|Insufficient evidence| K[Empty list]",
        " J --> L[Fixed generator]",
        " K --> M[NOT_FOUND]",
        "```",
        "",
        "The final retriever uses metadata to avoid confusing similarly named companies "
        "and fiscal years, BM25 to retrieve lexical candidates, and one LLM call to "
        "select evidence and reject questions whose required facts are not supported. "
        "The generator receives only original chunks created by `chunk_document`.",
        "",
        "### Analysis",
        "",
        *analysis_lines,
        "",
        "### Error analysis (V2)",
        "",
        f"Answerable questions missed by the evidence check: {len(answerable_misses)}.",
        *error_bullets(answerable_misses),
        "",
        f"Answerable questions incorrectly rejected: {len(answerable_false_rejects)}.",
        *error_bullets(answerable_false_rejects),
        "",
        f"Unanswerable questions incorrectly kept: {len(unanswerable_false_accepts)}.",
        *error_bullets(unanswerable_false_accepts),
        "",
    ]

    Path("ablation_report.md").write_text("\n".join(report), encoding="utf-8")
    print("Wrote ablation_summary.csv, ablation_details.csv and ablation_report.md")
    print("LLM usage:", hw4.USAGE.summary())


if __name__ == "__main__":
    main()
