"""
Agentic Swiss legal information retrieval pipeline using LangGraph.
 
Flow:
  expand_query (round 1, all 3 sources)
    -> retrieve_all
    -> dedup
    -> judge          (new docs only)
    -> check_satisfied
        YES -> finalize
        NO  -> refine_and_route  (agent picks one source + writes targeted query)
                -> retrieve_one
                -> dedup -> judge -> check_satisfied  (loop)
"""
 
import json
import logging
import operator
import re
import requests
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, TypedDict
 
import bm25s
from concurrent.futures import ThreadPoolExecutor, as_completed
import psycopg2
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import END, StateGraph
 
import os
load_dotenv()
 
 
# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
 
INFERENCE_URL  = "https://keshavsharma25--gemma4-generate.modal.run"
VECTOR_DB_PATH = "../laws_index"
EMBEDDING_MODEL = "BAAI/bge-m3"
DEVICE = "mps"
 
LAWS_BM25_PATH   = "../law_bm25"
COURTS_BM25_PATH = "../courts_bm25"
 
MAX_RETRIES         = 3
JUDGE_PASS_THRESHOLD = 60.0
VECTOR_TOP_K        = 50
BM25_TOP_K          = 25
 
LOGS_DIR = Path("../logs")
JUDGE_MAX_WORKERS = 8   # parallel threads for judge HTTP calls
 
SourceType = Literal["laws_vector", "laws_bm25", "courts_bm25"]
 
# Per-node thinking and token budget config.
# thinking     — True adds <|think|> prefix; gives better reasoning at the cost of latency.
# max_new_tokens — cap output length. Lower = faster. Tune per node based on expected output size:
#   expand_query:     small JSON with 3 queries          ->  256 is plenty
#   judge:            small JSON with 20 scores          ->  512 covers thinking + answer
#   check_satisfied:  small JSON with verdict + gaps     ->  512 covers thinking + answer
#   refine_and_route: single query string, no thinking   ->  128 is more than enough
THINKING_CONFIG = {
    "expand_query":     {"thinking": True,  "max_new_tokens": 256},
    "judge":            {"thinking": True,  "max_new_tokens": 512},
    "check_satisfied":  {"thinking": True,  "max_new_tokens": 512},
    "refine_and_route": {"thinking": False, "max_new_tokens": 128},
}
 
 
# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
 
def setup_logger(run_id: str) -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{run_id}.log"
 
    logger = logging.getLogger(run_id)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
 
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", "%Y-%m-%d %H:%M:%S")
 
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
 
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
 
    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info("Log file: %s", log_path.resolve())
    return logger
 
 
log: logging.Logger = logging.getLogger("legal_retrieval")
 
 
# ---------------------------------------------------------------------------
# External resources
# ---------------------------------------------------------------------------
 
def load_resources() -> dict:
    log.info("Loading embedding model: %s on %s", EMBEDDING_MODEL, DEVICE)
    t0 = time.time()
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
    laws_vectorstore = FAISS.load_local(
        VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True
    )
    log.info("FAISS loaded  (%.1fs)", time.time() - t0)
 
    log.info("Loading BM25 indices")
    laws_bm25   = bm25s.BM25.load(LAWS_BM25_PATH)
    courts_bm25 = bm25s.BM25.load(COURTS_BM25_PATH)
    log.info("BM25 indices loaded")
 
    conn = psycopg2.connect(
        host="localhost",
        database="testdb",
        user="keshavsharmaog",
        password=os.getenv("DATABASE_PASSWORD"),
        port=5432,
    )
    log.info("Postgres connected")
 
    return {
        "laws_vectorstore": laws_vectorstore,
        "laws_bm25": laws_bm25,
        "courts_bm25": courts_bm25,
        "pg_conn": conn,
    }
 
 
# ---------------------------------------------------------------------------
# Low-level retrieval helpers
# ---------------------------------------------------------------------------
 
def _fetch_bm25_docs(bm25_index, pg_conn, query: str, table: str, k: int) -> list[dict]:
    results, scores = bm25_index.retrieve(bm25s.tokenize(query), k=k)
    results, scores = results[0], scores[0]
 
    cur = pg_conn.cursor()
    docs = []
    for row_id, score in zip(results, scores):
        cur.execute(f"SELECT citation, text FROM {table} WHERE id = %s", (int(row_id),))
        row = cur.fetchone()
        if row:
            docs.append({"citation": row[0], "page_content": row[1], "score": float(score)})
    return docs
 
 
def retrieve_from_source(source: SourceType, query: str, resources: dict) -> list[dict]:
    if source == "laws_vector":
        raw = resources["laws_vectorstore"].similarity_search_with_score(query, k=VECTOR_TOP_K)
        return [
            {"citation": r[0].metadata["citation"], "page_content": r[0].page_content, "score": float(r[1])}
            for r in raw
        ]
    if source == "laws_bm25":
        return _fetch_bm25_docs(
            resources["laws_bm25"], resources["pg_conn"], query, "laws_corpus", BM25_TOP_K
        )
    if source == "courts_bm25":
        return _fetch_bm25_docs(
            resources["courts_bm25"], resources["pg_conn"], query, "court_corpus", BM25_TOP_K
        )
    raise ValueError(f"Unknown source: {source}")
 
 
# ---------------------------------------------------------------------------
# LLM call  —  Gemma 4 with thinking mode
# ---------------------------------------------------------------------------
 
# Gemma 4 enables thinking when the system prompt starts with this token.
_THINK_PREFIX = "<|think|>\n"
 
# The model wraps its internal chain-of-thought in this block.
# We log it for debugging but strip it before returning the answer.
_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)
 
 
def call_llm(system: str, user: str, label: str = "", thinking: bool = True, max_new_tokens: int = 512) -> str:
    """
    Call the Gemma 4 endpoint with a system + user message pair.
 
    thinking       — when True, prepends <|think|> to the system prompt.
    max_new_tokens  — hard cap on generated tokens. Lower = faster response.
 
    system  — role and task instructions for this call.
    user    — the specific input (query, document, citations, etc.).
    label   — short string identifying the calling node in log lines.
    """
    tag = f"[{label}] " if label else ""
    log.info("%sThinking: %s  max_new_tokens: %d", tag, "ON" if thinking else "OFF", max_new_tokens)
 
    system_with_thinking = (_THINK_PREFIX + system) if thinking else system
 
    log.debug("%sSystem (%d chars):\n%s", tag, len(system_with_thinking), system_with_thinking)
    log.debug("%sUser   (%d chars):\n%s", tag, len(user), user)
 
    payload = {
        "messages": [
            {"role": "system", "content": system_with_thinking},
            {"role": "user",   "content": user},
        ],
        "max_new_tokens": max_new_tokens,
    }
 
    t0 = time.time()
    response = requests.post(INFERENCE_URL, json=payload, timeout=120)
    response.raise_for_status()
    elapsed = time.time() - t0
 
    data = response.json()
    # deployment returns GenerateResponse: {"response": "...", "model": "..."}
    if isinstance(data, dict) and "response" in data:
        raw = data["response"]
    elif isinstance(data, str):
        raw = data
    else:
        raw = str(data)
 
    thought_match = _THOUGHT_RE.search(raw)
    if thought_match:
        log.debug("%sThought (%d chars):\n%s", tag, len(thought_match.group(0)), thought_match.group(0))
        answer = _THOUGHT_RE.sub("", raw).strip()
    else:
        answer = raw.strip()
 
    log.debug("%sAnswer (%.1fs, %d chars):\n%s", tag, elapsed, len(answer), answer)
    log.info("%sLLM done  %.1fs", tag, elapsed)
    return answer
 
 
# ---------------------------------------------------------------------------
# Prompts  —  split into (system, user) pairs for each node
# ---------------------------------------------------------------------------
 
# --- expand_query ---
 
SYS_EXPAND = (
    "You are an expert Swiss lawyer building a legal information retrieval system. "
    "You will be given a legal question in English and must generate search queries "
    "for three different databases. Think carefully about the area of Swiss law, "
    "the key legal concepts, the relevant statutory terms, and how Swiss courts phrase "
    "reasoning on this topic before writing your queries."
)
 
USR_EXPAND = """\
Legal question (English):
{query}
 
Generate search queries for three databases:
 
1. laws_vector  — semantic vector search over Swiss federal statutes.
   Write a natural-language German phrase that captures the legal concept.
   Example style: "Voraussetzungen des Anspruchs auf Invalidenrente"
 
2. laws_bm25    — BM25 keyword search over Swiss federal statutes.
   Write dense German legal keywords without stopwords.
   Example style: "Invalidenversicherung Anspruchsvoraussetzungen Erwerbsunfaehigkeit Grad"
 
3. courts_bm25  — BM25 keyword search over Swiss federal court decisions.
   Write German phrases that appear in judicial reasoning on this topic.
   Example style: "Anspruch IV-Rente Invaliditaetsgrad Bundesgericht Beurteilung"
 
Respond in exactly this JSON format and nothing else:
{{
  "laws_vector":  "<semantic German phrase>",
  "laws_bm25":   "<keyword string German>",
  "courts_bm25": "<court-reasoning phrase German>"
}}"""
 
 
# --- judge ---
 
SYS_JUDGE = (
    "You are a Swiss law expert acting as a strict relevance judge. "
    "You will be given an English legal question and a retrieved German legal provision. "
    "Reason carefully about the provision's relevance before scoring. "
    "Your scores must be honest — do not inflate them. "
    "Respond only in the JSON format requested."
)
 
USR_JUDGE = """\
Original legal question (English):
{query}
 
Retrieved legal provision (German):
Citation: {citation}
Text: {law_text}
 
Score each parameter from 0 to 5 (0 = not at all, 5 = perfectly):
 
1.  Subject matter alignment      — same area of law?
2.  Legal concept match           — core legal concepts present?
3.  Rights and obligations        — addresses rights/duties in question?
4.  Party relevance               — applies to the parties described?
5.  Procedural applicability      — governs relevant procedure or action?
6.  Jurisdictional fit            — Swiss federal law applicable here?
7.  Temporal validity             — currently in force?
8.  Specificity                   — specific rule rather than general principle?
9.  Actionability                 — directly supports a legal argument?
10. Citation necessity            — Swiss lawyer would cite this in a memo?
11. Definitional relevance        — defines a key term in the question?
12. Threshold / condition match   — addresses eligibility or conditions at issue?
13. Remedy / consequence          — governs outcomes or sanctions?
14. Cross-reference value         — points to other likely relevant provisions?
15. Burden of proof               — affects evidentiary standards?
16. Exception / limitation        — carves out exceptions relevant to the facts?
17. Institutional competence      — assigns authority to a relevant body?
18. Enforcement mechanism         — describes how rule is enforced?
19. Precedential alignment        — consistent with how Swiss courts approach this?
20. Completeness contribution     — including this citation makes the answer more complete?
 
Respond in exactly this JSON format and nothing else:
{{
  "scores": [s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14,s15,s16,s17,s18,s19,s20],
  "total": <sum>,
  "percentage": <total / 100 * 100>,
  "reasoning": "<one sentence>"
}}"""
 
 
# --- check_satisfied ---
 
SYS_SATISFIED = (
    "You are a Swiss law expert reviewing a set of retrieved legal citations. "
    "Assess whether a Swiss lawyer could write a complete, accurate answer to the question "
    "using only the provided citations. Be critical — identify concrete gaps rather than "
    "approving prematurely. When you identify a gap, be specific enough that a search query "
    "could be derived from your description. Respond only in the JSON format requested."
)
 
USR_SATISFIED = """\
Original legal question (English):
{query}
 
All accepted citations so far (with full German text):
{citations_block}
 
Are these citations sufficient?
 
Respond in exactly this JSON format and nothing else:
{{
  "verdict": "YES" or "NO",
  "gaps": "<one or two sentences: which legal area, article type, procedure, condition, or court interpretation is still missing>",
  "preferred_source": "laws_vector" or "laws_bm25" or "courts_bm25"
}}
 
preferred_source guidance:
- laws_vector   — gap is a substantive provision best found by semantic similarity
- laws_bm25     — gap is a specific article or term best found by exact keyword match
- courts_bm25   — gap is about judicial interpretation or application of the law"""
 
 
# --- refine_and_route ---
 
SYS_REFINE = (
    "You are an expert Swiss lawyer refining a legal database search. "
    "You will be given the original question, what has already been found, a specific gap "
    "description, and which database to search next. "
    "Write one precise search query optimised for that database's retrieval method. "
    "Output only the query string — no explanation, no numbering, no quotes."
)
 
USR_REFINE = """\
Original legal question (English):
{query}
 
Legal provisions already accepted (with full text):
{citations_block}
 
Gap that still needs to be filled:
{gap_remark}
 
Database to search: {source}
 
Query style for this database:
- laws_vector:  natural-language German phrase capturing the missing concept
- laws_bm25:    dense German legal keywords, no stopwords
- courts_bm25:  German phrasing as it appears in judicial reasoning
 
Write the single search query now:"""
 
 
# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
 
class AgentState(TypedDict):
    query: str
    pending_queries: dict              # {source: query_string}
    retrieved_docs: Annotated[list, operator.add]
    accepted_citations: Annotated[list, operator.add]
    accepted_citation_keys: set        # grows monotonically; used by dedup
    retry_count: int
    satisfied: bool
    gap_remark: str
    preferred_source: str
    final_citations: list[str]
 
 
# ---------------------------------------------------------------------------
# Node: expand_query
# ---------------------------------------------------------------------------
 
def expand_query(state: AgentState) -> dict:
    log.info("=== NODE: expand_query (round 1) ===")
    log.info("Query: %s", state["query"])
 
    cfg = THINKING_CONFIG["expand_query"]
    answer = call_llm(
        system=SYS_EXPAND,
        user=USR_EXPAND.format(query=state["query"]),
        label="expand_query",
        thinking=cfg["thinking"],
        max_new_tokens=cfg["max_new_tokens"],
    )
 
    queries = _parse_json(answer, default={})
    if not queries or not all(k in queries for k in ("laws_vector", "laws_bm25", "courts_bm25")):
        log.warning("Could not parse expand JSON — using raw text for all sources")
        queries = {
            "laws_vector":  answer.strip(),
            "laws_bm25":    answer.strip(),
            "courts_bm25":  answer.strip(),
        }
 
    log.info("Initial queries:")
    for src, q in queries.items():
        log.info("  [%-14s] %s", src, q)
 
    return {"pending_queries": queries}
 
 
# ---------------------------------------------------------------------------
# Node: retrieve_all  (round 1)
# ---------------------------------------------------------------------------
 
def retrieve_all(state: AgentState, resources: dict) -> dict:
    log.info("=== NODE: retrieve_all ===")
    docs = []
    for source, query in state["pending_queries"].items():
        log.info("  Querying [%s]: %s", source, query)
        t0 = time.time()
        source_docs = retrieve_from_source(source, query, resources)
        log.info("  -> %d docs  (%.2fs)", len(source_docs), time.time() - t0)
        for d in source_docs:
            d["source"] = source
            log.debug("    %s  score=%.4f", d["citation"], d["score"])
        docs.extend(source_docs)
    log.info("Total docs from all sources: %d", len(docs))
    return {"retrieved_docs": docs}
 
 
# ---------------------------------------------------------------------------
# Node: retrieve_one  (refinement rounds)
# ---------------------------------------------------------------------------
 
def retrieve_one(state: AgentState, resources: dict) -> dict:
    log.info("=== NODE: retrieve_one ===")
    source, query = next(iter(state["pending_queries"].items()))
    log.info("  Source: %s", source)
    log.info("  Query:  %s", query)
 
    t0 = time.time()
    docs = retrieve_from_source(source, query, resources)
    log.info("  -> %d docs  (%.2fs)", len(docs), time.time() - t0)
    for d in docs:
        d["source"] = source
        log.debug("    %s  score=%.4f", d["citation"], d["score"])
 
    return {"retrieved_docs": docs}
 
 
# ---------------------------------------------------------------------------
# Node: dedup
# Drops any doc whose citation already exists in accepted_citation_keys.
# Also deduplicates within this round's batch.
# Result: judge only ever sees genuinely new candidates.
# ---------------------------------------------------------------------------
 
def dedup(state: AgentState) -> dict:
    log.info("=== NODE: dedup ===")
    already  = state.get("accepted_citation_keys", set())
    seen_now: set[str] = set()
    fresh = []
 
    for doc in state["retrieved_docs"]:
        cit = doc["citation"]
        if cit in already or cit in seen_now:
            log.debug("  skip: %s", cit)
            continue
        seen_now.add(cit)
        fresh.append(doc)
 
    skipped_accepted   = sum(1 for d in state["retrieved_docs"] if d["citation"] in already)
    skipped_intraround = len(state["retrieved_docs"]) - skipped_accepted - len(fresh)
    log.info(
        "  %d retrieved -> %d fresh  (%d already accepted, %d intra-round dupes)",
        len(state["retrieved_docs"]), len(fresh), skipped_accepted, skipped_intraround,
    )
    return {"fresh_docs": fresh, "retrieved_docs": []}
 
 
# ---------------------------------------------------------------------------
# Node: judge  (parallelised)
# Scores only fresh_docs (dedup output) — never re-scores already accepted docs.
# HTTP calls to the inference endpoint are dispatched concurrently via threads.
# ---------------------------------------------------------------------------
 
def _judge_one(doc: dict, query: str, cfg: dict) -> dict:
    """Score a single document. Stateless — safe to run in a thread."""
    answer = call_llm(
        system=SYS_JUDGE,
        user=USR_JUDGE.format(
            query=query,
            citation=doc["citation"],
            law_text=doc["page_content"],
        ),
        label=f"judge:{doc['citation']}",
        thinking=cfg["thinking"],
        max_new_tokens=cfg["max_new_tokens"],
    )
    score, scores_list, reasoning = _parse_judge(answer)
    return {"doc": doc, "score": score, "scores_list": scores_list, "reasoning": reasoning}
 
 
def judge(state: AgentState) -> dict:
    log.info("=== NODE: judge ===")
    candidates = state.get("fresh_docs", [])
    log.info("Judging %d candidates  (workers=%d)", len(candidates), JUDGE_MAX_WORKERS)
 
    cfg = THINKING_CONFIG["judge"]
    results: list[dict | None] = [None] * len(candidates)
 
    with ThreadPoolExecutor(max_workers=JUDGE_MAX_WORKERS) as pool:
        future_to_idx = {
            pool.submit(_judge_one, doc, state["query"], cfg): idx
            for idx, doc in enumerate(candidates)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as exc:
                log.error("  Judge thread failed idx=%d: %s", idx, exc)
                results[idx] = {
                    "doc": candidates[idx], "score": 0.0,
                    "scores_list": [], "reasoning": f"thread error: {exc}",
                }
 
    accepted = []
    new_keys = set(state.get("accepted_citation_keys", set()))
 
    for idx, res in enumerate(results, 1):
        doc     = res["doc"]
        score   = res["score"]
        reasoning = res["reasoning"]
        verdict = "ACCEPT" if score >= JUDGE_PASS_THRESHOLD else "REJECT"
        log.info("  [%d/%d] %-6s  score=%.1f%%  %s  (from %s)",
                 idx, len(candidates), verdict, score, reasoning, doc.get("source", "?"))
        if res["scores_list"]:
            log.debug("    raw scores: %s", res["scores_list"])
 
        if score >= JUDGE_PASS_THRESHOLD:
            new_keys.add(doc["citation"])
            accepted.append({
                "citation":     doc["citation"],
                "page_content": doc["page_content"],
                "score":        score,
                "reasoning":    reasoning,
                "source":       doc.get("source", ""),
            })
 
    log.info("Accepted %d / %d this round", len(accepted), len(candidates))
    return {
        "accepted_citations":     accepted,
        "accepted_citation_keys": new_keys,
        "fresh_docs":             [],
        "retrieved_docs":         [],
    }
 
 
# ---------------------------------------------------------------------------
# Node: check_satisfied
# Receives full texts of all accepted citations.
# Outputs verdict, gap description, and preferred next source.
# ---------------------------------------------------------------------------
 
def check_satisfied(state: AgentState) -> dict:
    log.info("=== NODE: check_satisfied  (retry=%d/%d) ===", state["retry_count"], MAX_RETRIES)
 
    if state["retry_count"] >= MAX_RETRIES:
        log.info("Max retries reached — forcing satisfied=True")
        return {"satisfied": True, "retry_count": state["retry_count"] + 1}
 
    total = len(state["accepted_citations"])
    log.info("Accepted citations accumulated: %d", total)
 
    if total == 0:
        log.info("Nothing accepted yet — skipping LLM, forcing another round")
        return {
            "satisfied":        False,
            "retry_count":      state["retry_count"] + 1,
            "gap_remark":       "No relevant provisions found yet. Try broader or different search terms.",
            "preferred_source": "laws_vector",
        }
 
    citations_block = "\n\n".join(
        f"Citation: {c['citation']}  (score: {c['score']:.1f}%, from: {c['source']})\n"
        f"Text: {c['page_content']}"
        for c in state["accepted_citations"]
    )
 
    cfg = THINKING_CONFIG["check_satisfied"]
    answer = call_llm(
        system=SYS_SATISFIED,
        user=USR_SATISFIED.format(query=state["query"], citations_block=citations_block),
        label="satisfied_check",
        thinking=cfg["thinking"],
        max_new_tokens=cfg["max_new_tokens"],
    )
 
    parsed = _parse_json(answer, default={})
    verdict          = str(parsed.get("verdict", "NO")).strip().upper() == "YES"
    gap_remark       = parsed.get("gaps", "Gaps unspecified.")
    preferred_source = parsed.get("preferred_source", "laws_vector")
 
    log.info("Verdict:          %s", "SATISFIED" if verdict else "NOT SATISFIED")
    log.info("Gap remark:       %s", gap_remark)
    log.info("Preferred source: %s", preferred_source)
 
    return {
        "satisfied":        verdict,
        "retry_count":      state["retry_count"] + 1,
        "gap_remark":       gap_remark,
        "preferred_source": preferred_source,
    }
 
 
# ---------------------------------------------------------------------------
# Node: refine_and_route
# The agent reads the gap remark, accepted citation texts, and the recommended
# source, then writes ONE query specifically tuned for that source.
# ---------------------------------------------------------------------------
 
def refine_and_route(state: AgentState) -> dict:
    log.info("=== NODE: refine_and_route ===")
    source = state.get("preferred_source", "laws_vector")
    log.info("Target source: %s", source)
    log.info("Gap remark:    %s", state.get("gap_remark", ""))
 
    citations_block = "\n\n".join(
        f"Citation: {c['citation']}\nText: {c['page_content']}"
        for c in state["accepted_citations"]
    ) or "None accepted yet."
 
    cfg = THINKING_CONFIG["refine_and_route"]
    answer = call_llm(
        system=SYS_REFINE,
        user=USR_REFINE.format(
            query=state["query"],
            citations_block=citations_block,
            gap_remark=state.get("gap_remark", ""),
            source=source,
        ),
        label=f"refine:{source}",
        thinking=cfg["thinking"],
        max_new_tokens=cfg["max_new_tokens"],
    )
 
    # model outputs one line — take only the first non-empty line
    refined_query = next((l.strip() for l in answer.splitlines() if l.strip()), answer.strip())
    log.info("Refined query [%s]: %s", source, refined_query)
 
    return {"pending_queries": {source: refined_query}}
 
 
# ---------------------------------------------------------------------------
# Node: finalize
# ---------------------------------------------------------------------------
 
def finalize(state: AgentState) -> dict:
    log.info("=== NODE: finalize ===")
    seen: set[str] = set()
    unique = []
    for c in state["accepted_citations"]:
        if c["citation"] not in seen:
            seen.add(c["citation"])
            unique.append(c["citation"])
 
    log.info("Final citation count: %d", len(unique))
    for i, cit in enumerate(unique, 1):
        log.info("  [%d] %s", i, cit)
 
    return {"final_citations": unique}
 
 
# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
 
def route_after_satisfied(state: AgentState) -> str:
    route = "finalize" if state["satisfied"] else "refine_and_route"
    log.info("Routing -> %s", route)
    return route
 
 
# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
 
def _parse_json(raw: str, default):
    try:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            return json.loads(m.group())
    except (json.JSONDecodeError, ValueError):
        pass
    log.warning("JSON parse failed; returning default")
    return default
 
 
def _parse_judge(raw: str) -> tuple[float, list, str]:
    parsed = _parse_json(raw, default={})
    if parsed:
        return (
            float(parsed.get("percentage", 0)),
            parsed.get("scores", []),
            parsed.get("reasoning", ""),
        )
    m = re.search(r'"percentage"\s*:\s*([\d.]+)', raw)
    return (float(m.group(1)) if m else 0.0), [], ""
 
 
# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------
 
def build_graph(resources: dict):
    def _retrieve_all(state): return retrieve_all(state, resources)
    def _retrieve_one(state): return retrieve_one(state, resources)
 
    g = StateGraph(AgentState)
 
    g.add_node("expand_query",     expand_query)
    g.add_node("retrieve_all",     _retrieve_all)
    g.add_node("retrieve_one",     _retrieve_one)
    g.add_node("dedup",            dedup)
    g.add_node("judge",            judge)
    g.add_node("check_satisfied",  check_satisfied)
    g.add_node("refine_and_route", refine_and_route)
    g.add_node("finalize",         finalize)
 
    g.set_entry_point("expand_query")
    g.add_edge("expand_query",     "retrieve_all")
    g.add_edge("retrieve_all",     "dedup")
    g.add_edge("dedup",            "judge")
    g.add_edge("judge",            "check_satisfied")
 
    g.add_conditional_edges(
        "check_satisfied",
        route_after_satisfied,
        {"finalize": "finalize", "refine_and_route": "refine_and_route"},
    )
 
    g.add_edge("refine_and_route", "retrieve_one")
    g.add_edge("retrieve_one",     "dedup")
 
    g.add_edge("finalize", END)
    return g.compile()
 
 
# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
 
def run(query: str) -> str:
    global log
 
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = setup_logger(run_id)
 
    log.info("=" * 70)
    log.info("RUN ID  : %s", run_id)
    log.info("QUERY   : %s", query)
    log.info("CONFIG  : max_retries=%d  threshold=%.0f%%  vec_k=%d  bm25_k=%d",
             MAX_RETRIES, JUDGE_PASS_THRESHOLD, VECTOR_TOP_K, BM25_TOP_K)
    log.info("THINKING: %s", {k: f'{"ON" if v["thinking"] else "OFF"} max_tok={v["max_new_tokens"]}' for k, v in THINKING_CONFIG.items()})
    log.info("=" * 70)
 
    t_start = time.time()
    resources = load_resources()
    app = build_graph(resources)
 
    initial_state: AgentState = {
        "query":                  query,
        "pending_queries":        {},
        "retrieved_docs":         [],
        "fresh_docs":             [],
        "accepted_citations":     [],
        "accepted_citation_keys": set(),
        "retry_count":            0,
        "satisfied":              False,
        "gap_remark":             "",
        "preferred_source":       "laws_vector",
        "final_citations":        [],
    }
 
    final_state = app.invoke(initial_state)
    result = ";".join(final_state["final_citations"])
 
    log.info("=" * 70)
    log.info("DONE  total_time=%.1fs", time.time() - t_start)
    log.info("OUTPUT: %s", result)
    log.info("=" * 70)
 
    resources["pg_conn"].close()
    return result
 
 

if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else (
        "May a court lawfully order a three‑month extension of pre‑trial detention under Art. 221 Abs. 1 lit. b StPO (risk of collusion) consistent with the principle of proportionality when the accused—detained after an alleged late‑night assault and theft of a courier satchel containing, inter alia, €5,600—was remanded by an order dated 18 October 2024 for a maximum period up to 15 January 2025, the prosecutor sought an extension on 10 December 2024 primarily citing a concrete risk that the detainee would influence witnesses or tamper with evidence and a risk of reoffending, while the detainee opposed the extension on the ground that most witnesses have already been interviewed, the investigative steps still pending are essentially technical (phone data extraction, CCTV image analysis, and bank record checks), his release would therefore not jeopardize the inquiry, and the alleged victim has withdrawn the complaint—i.e. does the asserted concrete risk of collusion and considerations of proportionality justify a three‑month prolongation in these circumstances?"
    )
    print(run(query))