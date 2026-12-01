"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    ### YOUR CODE HERE
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table")
    if table is None:
        return ""

    # 1. 提取表格标题
    lines = []
    caption = table.find("caption")

    if caption:
        caption_text = caption.get_text(" ", strip=True)
        if caption_text:
            lines.append(caption_text)

    # 2. 提取列标题
    thead = table.find("thead")
    if thead:
        header_row = thead.find("tr")
    else:
        header_row = None

    if header_row is None:
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"], recursive=False)

            if len(cells) > 1 and all(c.name == "th" for c in cells):
                header_row = tr
                break

    if header_row:
        headers = []
        for c in header_row.find_all(["th", "td"], recursive=False):
            text = c.get_text(" ", strip=True)
            headers.append(text)
    else:
        headers = []

    # 3. 处理每一行数据
    for tr in table.find_all("tr"):
        if tr is header_row or tr.find_parent("thead") is not None:
            continue

        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue

        # 处理章节标题
        if len(cells) == 1:
            section = cells[0].get_text(" ", strip=True)
            if section:
                lines.append(section)
            continue

        row_label = cells[0].get_text(" ", strip=True)
        if not row_label:
            continue

        fields = []
        for column_index, cell in enumerate(cells[1:], start=1):
            value = cell.get_text(" ", strip=True)

            if not value:
                continue

            col_name = (
                headers[column_index]
                if column_index < len(headers)
                else f"Column {column_index}"
            )

            fields.append(f"{col_name}: {value}" if col_name else value)

        if not fields:
            lines.append(row_label)
            continue

        # 4. 拼接文本并检查长度
        line = " | ".join([row_label, *fields])

        if len(line) <= 400:
            lines.append(line)
        else:
            lines.extend(f"{row_label} | {field}" for field in fields)

    return "\n".join(lines)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")

    # 1. 提取 Metadata
    h1 = soup.find("h1")
    if h1 is None:
        raise ValueError(f"Missing company heading: {file_name}")

    company = re.sub(
        r"\s*\([^)]*\)\s*$", "",
        h1.get_text(" ", strip=True)
    ).strip()

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    heading = " ".join(
        x.get_text(" ", strip=True)
        for x in soup.find_all(["h1", "h2"], limit=3)
    )
    intro = title + " " + heading

    if re.search(r"earnings (?:conference )?call", intro, re.I):
        doc_type = "earnings_call"
        year_pattern = r"Full Year\s+(20\d{2})"
    elif re.search(r"results review", intro, re.I):
        doc_type = "research_report"
        year_pattern = r"FY\s*(20\d{2})\s+results review"
    else:
        doc_type = "annual_report"
        year_pattern = r"Annual Report\s+(20\d{2})"

    match = re.search(year_pattern, intro, re.I)
    if match is None:
        raise ValueError(f"Cannot find fiscal year: {file_name}")

    metadata = {
        "source": file_name,
        "company": company,
        "fiscal_year": int(match.group(1)),
        "doc_type": doc_type,
    }

    # 2. 清理 HTML
    for tag in soup.find_all(["nav", "script", "style"]):
        tag.decompose()

    body = soup.body or soup

    chunks = []
    buffer = ""
    section = company
    main_heading = ""

    # 3. 切分文本并控制 Chunk 长度
    def flush():
        nonlocal buffer
        if buffer.strip():
            chunks.append(
                Document(
                    page_content=buffer,
                    metadata={**metadata, "section": section}
                )
            )
            buffer = ""

    def add_text(text: str, prefix: str):
        nonlocal buffer

        for raw_line in text.splitlines():
            line = raw_line.strip()

            while line:
                header = (prefix + "\n") if prefix and not buffer else ""
                available = (
                    MAX_CHUNK_CHARS
                    - len(buffer)
                    - len(header)
                    - (1 if buffer else 0)
                )

                if available <= 0:
                    flush()
                    continue

                if len(line) <= available:
                    buffer += ("\n" if buffer else header) + line
                    break

                if buffer:
                    flush()
                    continue

                cut = line.rfind(" ", 0, available + 1)
                if cut <= 0:
                    cut = available

                buffer = header + line[:cut].rstrip()
                flush()
                line = line[cut:].lstrip()

    # 4. 按原始顺序处理正文、标题和表格
    for tag in body.find_all(
        ["h1", "h2", "h3", "p", "li", "table"]
    ):
        if tag.name in ("h1", "h2", "h3"):
            flush()
            label = tag.get_text(" ", strip=True)

            if tag.name == "h2":
                main_heading = label

            if tag.name == "h3":
                section = (
                    f"{main_heading} | {label}"
                    if main_heading else label
                )
            else:
                section = label

            continue

        if tag.name == "table":
            flush()

            caption = tag.find("caption")
            caption_text = (
                caption.get_text(" ", strip=True)
                if caption else ""
            )

            table_text = table_to_text(str(tag))
            table_lines = table_text.splitlines()

            if caption_text and table_lines and table_lines[0] == caption_text:
                table_text = "\n".join(table_lines[1:])

            prefix = " | ".join(
                x for x in (section, caption_text) if x
            )

            add_text(table_text, prefix)
            flush()

        else:
            content = tag.get_text(" ", strip=True)
            if content:
                add_text(content, section)

    flush()
    return chunks



def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    #LLM
    llm = make_llm(
        temperature=0.0,
        thinking=True,
        max_tokens=256
    )

    #Prompt
    prompt = f"""Extract structured search intent from the financial question below.
Do NOT answer the question. Return ONLY a valid JSON object with exactly these keys:
- "companies": a JSON array of company-name strings
- "fiscal_year": an integer year, or null
- "doc_type": exactly one of "annual_report", "earnings_call", "research_report"

Rules:
1. Companies are the businesses whose information the user requests.
   For comparisons, list ALL compared companies.
   Do not include brokers, equity research firms, audit firms,
   people, segments or geographical regions.
   Keep names exactly as written in the question,
   even if a name seems unfamiliar or nonexistent.
   Remove possessive endings.
2. The fiscal year is the year explicitly mentioned in the QUESTION,
   NOT the publication year of the document containing the answer.
   Use null when no year is mentioned.
3. Use earnings_call for questions about earnings or conference calls,
   including guidance given during them.
   Use research_report for broker ratings, target prices,
   analyst forecasts, and results reviews.
   Otherwise use annual_report.
4. No Markdown fences, explanation, or extra fields.

Question: {question}
JSON:"""

    # 3. 调用 LLM，并解析 JSON
    for attempt in range(2):
        raw = str(llm.invoke(prompt).content).strip()

        try:
            parsed = json.loads(raw)

            # 检查输出格式，不修改 LLM 的判断
            if (
                isinstance(parsed, dict)
                and isinstance(parsed.get("companies"), list)
                and all(isinstance(c, str) for c in parsed["companies"])
                and (
                    parsed.get("fiscal_year") is None
                    or type(parsed["fiscal_year"]) is int
                )
                and parsed.get("doc_type") in DOC_TYPES
            ):
                return {
                    "companies": parsed["companies"],
                    "fiscal_year": parsed["fiscal_year"],
                    "doc_type": parsed["doc_type"]
                }

        except (json.JSONDecodeError, TypeError):
            pass

        prompt += "\nIMPORTANT: Return exactly one valid JSON object with the required fields."

    raise ValueError(f"Invalid LLM response: {raw[:200]}")


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    from rank_bm25 import BM25Okapi

    #分词：将每个 Chunk 转换为 Token 列表
    tokenized_corpus = [
        re.findall(
            r"[a-z]+|\d+(?:[.,]\d+)*",
            chunk.page_content.lower()
        )
        for chunk in chunks
    ]

    #建立 BM25 索引
    bm25 = BM25Okapi(tokenized_corpus) if chunks else None

    #建立 Metadata 索引
    by_company = {}
    by_doc_type = {}
    by_year = {}

    for i, chunk in enumerate(chunks):
        meta = chunk.metadata

        company = company_key(meta.get("company", ""))
        doc_type = meta.get("doc_type")
        year = meta.get("fiscal_year")

        if company:
            by_company.setdefault(company, []).append(i)

        if doc_type:
            by_doc_type.setdefault(doc_type, []).append(i)

        if year is not None:
            by_year.setdefault(year, []).append(i)

    #完整索引
    return {
        "chunks": chunks,
        "bm25": bm25,
        "by_company": by_company,
        "by_doc_type": by_doc_type,
        "by_year": by_year
    }



def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    # 1. Parse the question.
    query = parse_query(question)
    if not isinstance(query, dict):
        return []

    companies = query.get("companies") or []
    year = as_year(query.get("fiscal_year"))
    doc_type = query.get("doc_type")

    if not companies or doc_type not in DOC_TYPES:
        return []
    if not index.get("chunks") or index.get("bm25") is None:
        return []

    company_keys = list(dict.fromkeys(
        company_key(name) for name in companies if str(name).strip()
    ))
    if not company_keys or len(company_keys) > MAX_RETRIEVED:
        return []

    # 2. Metadata filtering: keep only the requested companies,
    #    document type, and documents that can contain the requested year.
    def year_is_covered(document_year: Any) -> bool:
        doc_year = as_year(document_year)

        if year is None:
            return True
        if doc_year is None:
            return False

        if doc_type == "annual_report":
            # FY2025 report contains FY2025 and FY2024 columns.
            return doc_year in {year, year + 1}

        if doc_type == "earnings_call":
            # FY2025 call covers FY2025 results and FY2026 outlook.
            return doc_year in {year, year - 1}

        if doc_type == "research_report":
            # FY2025 results review covers FY2025 actuals and FY2026/FY2027 estimates.
            return doc_year in {year, year - 1, year - 2}

        return False

    chunks = index["chunks"]
    by_company = index["by_company"]
    company_candidates: dict[str, list[int]] = {}

    for company in company_keys:
        candidates = []

        for chunk_id in by_company.get(company, []):
            meta = chunks[chunk_id].metadata or {}

            if meta.get("doc_type") != doc_type:
                continue
            if not year_is_covered(meta.get("fiscal_year")):
                continue

            candidates.append(chunk_id)

        # A comparison cannot be answered if any target company has no
        # document matching the requested metadata.
        if not candidates:
            return []

        company_candidates[company] = candidates

    # 3. BM25 ranks only the metadata-eligible chunks.
    #    Use the same tokenizer as build_index().
    query_tokens = re.findall(
        r"[a-z]+|\d+(?:[.,]\d+)*",
        question.lower()
    )
    if not query_tokens:
        return []

    scores = index["bm25"].get_scores(query_tokens)

    # Retrieve a candidate pool for each company separately.
    # This prevents one company from occupying the entire pool in comparisons.
    candidates_per_company = 12
    candidate_ids = []

    for company in company_keys:
        ranked = sorted(
            company_candidates[company],
            key=lambda i: float(scores[i]),
            reverse=True
        )
        candidate_ids.extend(ranked[:candidates_per_company])

    # Preserve order while removing any duplicate indices.
    candidate_ids = list(dict.fromkeys(candidate_ids))
    if not candidate_ids:
        return []

    # 4. One DeepSeek call performs evidence reranking and answerability checking.
    passages = []

    for number, chunk_id in enumerate(candidate_ids, start=1):
        chunk = chunks[chunk_id]
        meta = chunk.metadata or {}

        passages.append(
            f"[{number}] "
            f"source={meta.get('source', '')} | "
            f"company={meta.get('company', '')} | "
            f"document_fiscal_year={meta.get('fiscal_year', '')} | "
            f"doc_type={meta.get('doc_type', '')} | "
            f"section={meta.get('section', '')}\n"
            f"{chunk.page_content}"
        )

    prompt = f"""You are selecting evidence for a financial-report question.
Do not answer the question. Use ONLY the numbered passages below.

Question: {question}
Target companies: {companies}
Requested fiscal year: {year}
Requested document type: {doc_type}

Select passages only when they contain direct evidence for a fact required
to answer the question.

Rules:
1. Check the company in each passage. Do not confuse companies with similar names.
2. Check the requested fiscal year. An annual-report passage may contain two
    year columns; select it only if the requested year's value is actually shown.
3. For an earnings call, distinguish reported results from guidance for a future year.
4. For a research report, distinguish actual results from forecasts and peer-company data.
5. For a person or auditor, check who held the role at the requested date.
6. A passage that merely mentions the topic, but does not contain the requested
    fact, is not sufficient.
7. For a comparison, select evidence for EVERY target company.
8. Do not infer missing figures, use outside knowledge, or invent evidence.
9. If any required fact is not supported by the passages, set answerable to false.
10. Return at most {MAX_RETRIEVED} passage IDs, best evidence first.

Passages:
{chr(10).join(passages)}

Return ONLY one JSON object in this exact format:
{{"answerable": true, "selected_ids": [1, 3]}}
If the evidence is insufficient:
{{"answerable": false, "selected_ids": []}}
"""

    llm = make_llm(thinking=True, max_tokens=2048)
    decision = None

    # Retry once only if the response is not valid JSON.
    for attempt in range(2):
        raw = str(llm.invoke(prompt).content).strip()
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)

        if match:
            try:
                decision = json.loads(match.group(0))
                break
            except json.JSONDecodeError:
                pass

        prompt += "\nYour previous response was not valid JSON. Return only the required JSON object."

    if not isinstance(decision, dict):
        return []
    if decision.get("answerable") is not True:
        return []

    selected_ids = decision.get("selected_ids")
    if not isinstance(selected_ids, list):
        return []

    selected_chunk_ids = []

    for number in selected_ids:
        if type(number) is not int or not (1 <= number <= len(candidate_ids)):
            continue

        chunk_id = candidate_ids[number - 1]
        if chunk_id not in selected_chunk_ids:
            selected_chunk_ids.append(chunk_id)

    selected_chunk_ids = selected_chunk_ids[:MAX_RETRIEVED]
    if not selected_chunk_ids:
        return []

    # A comparison must contain evidence for every requested company.
    selected_companies = {
        company_key(chunks[i].metadata.get("company", ""))
        for i in selected_chunk_ids
    }
    if not set(company_keys).issubset(selected_companies):
        return []

    # Return the original Documents created by chunk_document().
    return [chunks[i] for i in selected_chunk_ids]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
