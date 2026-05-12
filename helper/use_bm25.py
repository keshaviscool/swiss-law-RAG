import bm25s
import pickle

# loading data
with open("../output/abs_docstore.pkl", "rb") as f:
    abs_docstore = pickle.load(f)

with open("../output/art_docstore.pkl", "rb") as f:
    art_docstore = pickle.load(f)

corpus = list(abs_docstore) + list(art_docstore)


# loading retriever
bm25_retriever = bm25s.BM25.load("../law_bm25")


def search(query, k=5):
    results, scores = bm25_retriever.retrieve(bm25s.tokenize(query), k=k)
    results = results[0]
    final_results = []
    for idx, score in zip(results, scores):
        final_results.append(corpus[idx])

    return final_results, scores