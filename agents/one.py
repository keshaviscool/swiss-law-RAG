from langgraph.graph import StateGraph
from typing import TypedDict, Any, Optional, List, Union, Literal
from dotenv import load_dotenv
import os
load_dotenv()

# load bm25
import bm25s
courts_bm25_loaded = bm25s.BM25.load("../courts_bm25")
laws_bm25_loaded = bm25s.BM25.load("../law_bm25")

# postgres connection
import psycopg2
conn = psycopg2.connect(
    host="localhost",
    database="testdb",
    user="keshavsharmaog",
    password=os.getenv("DATABASE_PASSWORD"),
    port=5432
)
curr = conn.cursor()

# vectordatabase
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "mps"},
    encode_kwargs={"normalize_embeddings": True},
)
laws_vectorstore = FAISS.load_local("../laws_index", embeddings, allow_dangerous_deserialization=True)


# defining tools
def bm25_retriever(query: str, type: Literal["laws", "court"], k: int = 5) -> List[str]:
    if type == "laws":
        results, scores = laws_bm25_loaded.retrieve(bm25s.tokenize(query), k=k)
        results, scores = results[0], scores[0]
    elif type == "court":
        results, scores = courts_bm25_loaded.retrieve(bm25s.tokenize(query), k=k)
        results, scores = results[0], scores[0]
    else:
        raise ValueError("Invalid type. Must be 'laws' or 'court'.")
    
    final_results = []
    for i in range(len(results)):
        curr.execute(f"SELECT * FROM {'laws_corpus' if type == 'laws' else 'court_corpus'} WHERE id = {results[i]}")
        citation, text, _id = curr.fetchone()
        final_results.append({
            "citation": citation,
            "text": text,
            "score": scores[i]
        })
    return final_results

def vectorstore_retriever(query: str, k: int = 5) -> List[str]:
    results = laws_vectorstore.similarity_search_with_score(query, k=k)
    final_results = []
    for res in results:
        final_results.append({
            "citation": res[0].metadata["citation"],
            "text": res[0].page_content,
            "score": res[1]
        })
    return final_results



