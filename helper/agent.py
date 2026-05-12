import json
import logging
import operator
import re
import requests
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import END, StateGraph


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

INFERENCE_URL = "https://keshavsharma25--gemma4-generate.modal.run"
VECTOR_DB_PATH = "../laws_index"
EMBEDDING_MODEL = "BAAI/bge-m3"
DEVICE = "mps"

MAX_RETRIES = 2
JUDGE_PASS_THRESHOLD = 60.0
TOP_K_RETRIEVAL = 8

LOGS_DIR = Path("../logs")


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logger(run_id: str) -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{run_id}.log"

    logger = logging.getLogger(run_id)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(fmt)
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info("Log file: %s", log_path.resolve())
    return logger


# module-level logger placeholder; replaced per run() call
log: logging.Logger = logging.getLogger("legal_retrieval")


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

def load_vectorstore():
    log.info("Loading embedding model: %s (device=%s)", EMBEDDING_MODEL, DEVICE)
    t0 = time.time()
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
    log.info("Loading FAISS index from: %s", VECTOR_DB_PATH)
    store = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    log.info("Vectorstore ready  (%.1fs)", time.time() - t0)
    return store


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def call_llm(prompt: str, label: str = "") -> str:
    tag = f"[{label}] " if label else ""
    log.debug("%sPrompt (%d chars):\n%s", tag, len(prompt), prompt)

    t0 = time.time()
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }
        ]
    }
    response = requests.post(INFERENCE_URL, json=payload, timeout=120)
    response.raise_for_status()
    elapsed = time.time() - t0

    data = response.json()
    if isinstance(data, str):
        raw = data
    elif "choices" in data:
        raw = data["choices"][0]["message"]["content"]
    elif "content" in data:
        content = data["content"]
        raw = content[0].get("text", "") if isinstance(content, list) else content
    else:
        raw = str(data)

    log.debug("%sResponse (%.1fs, %d chars):\n%s", tag, elapsed, len(raw), raw)
    log.info("%sLLM call done  %.1fs", tag, elapsed)
    return raw


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

QUERY_EXPANSION_PROMPT = """You are an expert Swiss lawyer. A client has presented the following legal question in English.

Legal question:
{query}

Your task is to produce search queries that will retrieve the most relevant Swiss federal laws and court decisions from a German-language vector database.

Think step by step:
1. What area of Swiss law is this? (e.g. civil, criminal, administrative, social insurance, contract, family, corporate)
2. What are the key legal concepts, rights, or obligations at stake?
3. What are the relevant parties or entities involved?
4. What specific legal actions, procedures, or remedies are implicated?

Then produce exactly 5 concise German search queries (one per line, no numbering, no explanation) that together cover the legal question from different angles. Use standard Swiss legal German terminology. Focus on legal concepts, not the facts of the case.

Output only the 5 queries, one per line."""


JUDGE_PROMPT = """You are a Swiss law expert acting as a relevance judge.

Original legal question (English):
{query}

Retrieved legal provision (German):
Citation: {citation}
Text: {law_text}

Evaluate how relevant this legal provision is to answering the legal question. Score each of the following 20 parameters from 0 to 5:

1. Subject matter alignment - does the provision address the same area of law?
2. Legal concept match - are the core legal concepts present?
3. Rights and obligations coverage - does it address the rights/duties in question?
4. Party relevance - does it apply to the parties described?
5. Procedural applicability - does it govern the relevant procedure or action?
6. Jurisdictional fit - is it Swiss federal law applicable to the situation?
7. Temporal validity - is this a currently applicable provision?
8. Specificity - is this a specific rule rather than a general principle?
9. Actionability - could this provision directly support a legal argument?
10. Citation necessity - would a Swiss lawyer cite this in an advice memo on this question?
11. Definitional relevance - does it define a key term in the question?
12. Threshold or condition match - does it address eligibility or conditions at issue?
13. Remedy or consequence coverage - does it govern outcomes or sanctions relevant here?
14. Cross-reference value - does it point to other likely relevant provisions?
15. Burden of proof relevance - does it affect evidentiary standards in this context?
16. Exception or limitation applicability - does it carve out exceptions relevant to the facts?
17. Institutional competence - does it assign authority to a body relevant to the question?
18. Enforcement mechanism - does it describe how a rule is enforced in this context?
19. Precedential alignment - is this consistent with how Swiss courts approach this issue?
20. Completeness contribution - does including this citation make the answer more complete?

Respond in this exact JSON format and nothing else:
{{
  "scores": [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20],
  "total": <sum>,
  "percentage": <total / 100 * 100>,
  "reasoning": "<one sentence>"
}}"""


SATISFIED_PROMPT = """You are a Swiss law expert reviewing a set of retrieved legal citations.

Original legal question (English):
{query}

Retrieved citations so far:
{citations_block}

Answer only YES or NO followed by one sentence of reasoning.
- YES if: the citations together sufficiently cover the legal question such that a Swiss lawyer could write a competent answer citing only these sources.
- NO if: there are obvious gaps — missing statutes, missing procedural rules, or the question touches an area none of the citations address.

Response format:
VERDICT: YES
REASON: <sentence>

or

VERDICT: NO
REASON: <sentence>"""


REFINE_PROMPT = """You are an expert Swiss lawyer. Your previous searches for the following legal question did not find sufficient sources.

Legal question:
{query}

Legal provisions found so far (likely incomplete):
{citations_block}

Read the text of each provision above carefully. Identify which aspects of the legal question are NOT yet addressed by these provisions — missing procedures, missing conditions, missing institutions, missing remedies, or adjacent statutes that must be read together.

Produce 5 new German search queries that target exactly those gaps. One query per line, no numbering, no explanation."""


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    query: str
    search_queries: list[str]
    retrieved_docs: Annotated[list, operator.add]
    accepted_citations: Annotated[list, operator.add]
    retry_count: int
    satisfied: bool
    final_citations: list[str]


# ---------------------------------------------------------------------------
# Node: expand query
# ---------------------------------------------------------------------------

def expand_query(state: AgentState) -> dict:
    log.info("=== NODE: expand_query ===")
    log.info("Query: %s", state["query"])

    prompt = QUERY_EXPANSION_PROMPT.format(query=state["query"])
    raw = call_llm(prompt, label="expand_query")
    queries = [line.strip() for line in raw.strip().splitlines() if line.strip()][:5]

    log.info("Generated %d search queries:", len(queries))
    for i, q in enumerate(queries, 1):
        log.info("  [%d] %s", i, q)

    return {"search_queries": queries}


# ---------------------------------------------------------------------------
# Node: retrieve
# ---------------------------------------------------------------------------

def retrieve(state: AgentState, vectorstore) -> dict:
    log.info("=== NODE: retrieve  (retry=%d) ===", state["retry_count"])
    log.info("Running %d search queries against vector DB", len(state["search_queries"]))

    docs = []
    seen_citations = set()

    for i, q in enumerate(state["search_queries"], 1):
        log.info("  Query [%d]: %s", i, q)
        t0 = time.time()
        results = vectorstore.similarity_search_with_score(q, k=TOP_K_RETRIEVAL)
        log.info("    -> %d results  (%.2fs)", len(results), time.time() - t0)

        new_this_query = 0
        for doc, score in results:
            citation = doc.metadata.get("citation", "")
            if not citation or citation in seen_citations:
                log.debug("    skip (duplicate or no citation): %s", citation)
                continue
            seen_citations.add(citation)
            docs.append({
                "citation": citation,
                "page_content": doc.page_content,
                "score": float(score),
            })
            log.debug("    + %-45s  sim=%.4f", citation, score)
            new_this_query += 1
        log.info("    -> %d new unique docs from this query", new_this_query)

    log.info("Total unique docs retrieved this round: %d", len(docs))
    return {"retrieved_docs": docs}


# ---------------------------------------------------------------------------
# Node: judge
# ---------------------------------------------------------------------------

def parse_judge_response(raw: str) -> tuple[float, list[int], str]:
    try:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
            return (
                float(data.get("percentage", 0)),
                data.get("scores", []),
                data.get("reasoning", ""),
            )
    except (json.JSONDecodeError, ValueError):
        pass
    match = re.search(r'"percentage"\s*:\s*([\d.]+)', raw)
    if match:
        return float(match.group(1)), [], ""
    return 0.0, [], ""


def judge_documents(state: AgentState) -> dict:
    log.info("=== NODE: judge_documents ===")
    already_accepted = {c["citation"] for c in state.get("accepted_citations", [])}
    candidates = [d for d in state["retrieved_docs"] if d["citation"] not in already_accepted]
    log.info("Candidates to judge: %d  (skipping %d already accepted)",
             len(candidates), len(state["retrieved_docs"]) - len(candidates))

    accepted = []
    for idx, doc in enumerate(candidates, 1):
        log.info("  [%d/%d] Judging: %s", idx, len(candidates), doc["citation"])
        prompt = JUDGE_PROMPT.format(
            query=state["query"],
            citation=doc["citation"],
            law_text=doc["page_content"],
        )
        raw = call_llm(prompt, label=f"judge:{doc['citation']}")
        score, scores, reasoning = parse_judge_response(raw)

        verdict = "ACCEPT" if score >= JUDGE_PASS_THRESHOLD else "REJECT"
        log.info("    -> %-6s  score=%.1f%%", verdict, score)
        log.info("    -> reasoning: %s", reasoning)
        if scores:
            log.debug("    -> raw scores (1-20): %s", scores)

        if score >= JUDGE_PASS_THRESHOLD:
            accepted.append({
                "citation": doc["citation"],
                "page_content": doc["page_content"],
                "score": score,
                "reasoning": reasoning,
            })

    log.info("Accepted %d / %d candidates this round", len(accepted), len(candidates))
    return {"accepted_citations": accepted, "retrieved_docs": []}


# ---------------------------------------------------------------------------
# Node: check satisfaction
# ---------------------------------------------------------------------------

def check_satisfied(state: AgentState) -> dict:
    log.info("=== NODE: check_satisfied  (retry=%d / %d) ===",
             state["retry_count"], MAX_RETRIES)

    if state["retry_count"] >= MAX_RETRIES:
        log.info("Max retries reached — forcing satisfied=True")
        return {"satisfied": True}

    total_accepted = len(state["accepted_citations"])
    log.info("Total accepted citations accumulated: %d", total_accepted)

    if not state["accepted_citations"]:
        log.info("No accepted citations yet — forcing another retrieval round")
        return {"satisfied": False, "retry_count": state["retry_count"] + 1}

    citations_block = "\n".join(
        f"- {c['citation']} (score: {c['score']:.1f}%)"
        for c in state["accepted_citations"]
    )
    prompt = SATISFIED_PROMPT.format(
        query=state["query"],
        citations_block=citations_block,
    )
    raw = call_llm(prompt, label="satisfied_check")

    after_verdict = raw.upper().split("VERDICT:")[-1][:10]
    verdict = "YES" in after_verdict

    reason_match = re.search(r'REASON:\s*(.+)', raw, re.IGNORECASE)
    reason = reason_match.group(1).strip() if reason_match else "n/a"

    log.info("Satisfaction verdict: %s", "SATISFIED" if verdict else "NOT SATISFIED")
    log.info("Reason: %s", reason)

    return {
        "satisfied": verdict,
        "retry_count": state["retry_count"] + 1,
    }


# ---------------------------------------------------------------------------
# Node: refine query
# ---------------------------------------------------------------------------

def refine_query(state: AgentState) -> dict:
    log.info("=== NODE: refine_query ===")
    log.info("Building refinement prompt with %d accepted citation texts",
             len(state["accepted_citations"]))

    if state["accepted_citations"]:
        citations_block = "\n\n".join(
            f"Citation: {c['citation']}\nText: {c['page_content']}"
            for c in state["accepted_citations"]
        )
    else:
        citations_block = "None found yet."

    prompt = REFINE_PROMPT.format(
        query=state["query"],
        citations_block=citations_block,
    )
    raw = call_llm(prompt, label="refine_query")
    queries = [line.strip() for line in raw.strip().splitlines() if line.strip()][:5]

    log.info("Refined search queries (%d):", len(queries))
    for i, q in enumerate(queries, 1):
        log.info("  [%d] %s", i, q)

    return {"search_queries": queries}


# ---------------------------------------------------------------------------
# Node: finalize
# ---------------------------------------------------------------------------

def finalize(state: AgentState) -> dict:
    log.info("=== NODE: finalize ===")
    seen = set()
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

def route_after_satisfaction(state: AgentState) -> str:
    route = "finalize" if state["satisfied"] else "refine_query"
    log.info("Routing -> %s", route)
    return route


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

def build_graph(vectorstore):
    def _retrieve(state):
        return retrieve(state, vectorstore)

    graph = StateGraph(AgentState)

    graph.add_node("expand_query", expand_query)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("judge_documents", judge_documents)
    graph.add_node("check_satisfied", check_satisfied)
    graph.add_node("refine_query", refine_query)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("expand_query")
    graph.add_edge("expand_query", "retrieve")
    graph.add_edge("retrieve", "judge_documents")
    graph.add_edge("judge_documents", "check_satisfied")
    graph.add_conditional_edges(
        "check_satisfied",
        route_after_satisfaction,
        {"finalize": "finalize", "refine_query": "refine_query"},
    )
    graph.add_edge("refine_query", "retrieve")
    graph.add_edge("finalize", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_query(query: str) -> str:
    global log

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = setup_logger(run_id)

    log.info("=" * 70)
    log.info("RUN ID : %s", run_id)
    log.info("QUERY  : %s", query)
    log.info("CONFIG : max_retries=%d  judge_threshold=%.0f%%  top_k=%d",
             MAX_RETRIES, JUDGE_PASS_THRESHOLD, TOP_K_RETRIEVAL)
    log.info("=" * 70)

    t_start = time.time()

    vectorstore = load_vectorstore()
    app = build_graph(vectorstore)

    initial_state: AgentState = {
        "query": query,
        "search_queries": [],
        "retrieved_docs": [],
        "accepted_citations": [],
        "retry_count": 0,
        "satisfied": False,
        "final_citations": [],
    }

    final_state = app.invoke(initial_state)
    result = ";".join(final_state["final_citations"])

    elapsed = time.time() - t_start
    log.info("=" * 70)
    log.info("DONE  total_time=%.1fs", elapsed)
    log.info("OUTPUT: %s", result)
    log.info("=" * 70)

    return result


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else (
        "What are the conditions for receiving disability insurance benefits in Switzerland?"
    )
    print(run_query(query))