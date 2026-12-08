"""RAG for the investigation agent (project 2B, step 9): search the bank's guidance, at three levels of sophistication.

RAG (retrieval-augmented generation) = before or while answering, the model RETRIEVES relevant passages from a
document collection and uses them. Here the collection is `knowledge/aml/*.md` (typologies, red flags, a fictional
level-1 procedure, data caveats), and retrieval is offered to Claude as one more tool, `search_guidance`.

Pipeline
1. Chunking: each markdown section (## heading) is one chunk, id = "<file stem>#<heading slug>" (stable, citable).
   Sections longer than `max_words` are split into numbered parts. Small, self-contained chunks retrieve better
   than whole documents and cost fewer tokens.
2. Retrieval, three levels:
   - basic, `bm25`: keyword matching. BM25 scores a chunk by how many query words it contains, weighting rare
     words more (IDF) and saturating repeated words (k1), normalised by chunk length (b). Written here in 20 lines.
   - medium, `dense`: semantic search. A small embedding model (sentence-transformers, all-MiniLM-L6-v2, 384
     numbers per text) turns the query and each chunk into vectors; similar meanings give close vectors (cosine).
     Finds "phone the client" for a chunk about "contact the customer". `hybrid` fuses BM25 and dense rankings with
     Reciprocal Rank Fusion (RRF: score = sum of 1 / (60 + rank)), robust and parameter-free.
   - advanced, `rerank`: hybrid gives 20 candidates; a CROSS-ENCODER (ms-marco-MiniLM-L-6-v2) reads each (query,
     chunk) pair together and scores relevance more precisely than vectors computed separately; keep the top k.
3. Evaluation (`evaluate_retrieval`): recall@k (is a correct chunk in the top k?) and MRR (mean of 1 / rank of the
   first correct chunk) on `knowledge/aml/eval_questions.yaml`, questions written with other words than the guidance.

Models run on CPU (small, and the GPU stays free); they are downloaded from Hugging Face on first use.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LEVELS = ["bm25", "dense", "hybrid", "rerank"]
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on for and or is are be by with as at it its this that from was were not no do does "
           "i my me we our you your they their what which how when why should can could".split())  # fmt: skip


@dataclass
class Chunk:
    id: str
    doc: str
    title: str
    text: str


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def tokens(s: str) -> list[str]:
    return [t for t in TOKEN.findall(s.lower()) if t not in STOP]


def load_chunks(folder: str | Path, max_words: int = 220) -> list[Chunk]:
    """One chunk per '## ' section of every markdown file (the part before the first section = '<doc>#intro')."""
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.md")):
        doc, title, buf = path.stem, "intro", []
        sections: list[tuple[str, list[str]]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                sections.append((title, buf))
                title, buf = line[3:].strip(), []
            elif not line.startswith("# "):
                buf.append(line)
        sections.append((title, buf))
        for title, lines in sections:
            words = " ".join(x.strip() for x in lines if x.strip()).split()
            if not words:
                continue
            parts = [words[i:i + max_words] for i in range(0, len(words), max_words)]
            for n, part in enumerate(parts, start=1):
                cid = f"{doc}#{slug(title)}" + (f"-{n}" if len(parts) > 1 else "")
                chunks.append(Chunk(cid, doc, title, " ".join(part)))
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids: two sections share a heading in the same file")
    return chunks


class BM25:
    """Okapi BM25 (Robertson and Zaragoza, 2009) with the usual k1 = 1.5, b = 0.75."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.toks = [tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(len(t) for t in self.toks) / max(1, len(self.toks))
        df = Counter(w for t in self.toks for w in set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    def scores(self, query: str) -> np.ndarray:
        q = tokens(query)
        out = np.zeros(len(self.toks))
        for i, (tf, toks) in enumerate(zip(self.tf, self.toks, strict=True)):
            norm = self.k1 * (1 - self.b + self.b * len(toks) / self.avg)
            out[i] = sum(self.idf.get(w, 0.0) * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion (Cormack et al., 2009): items ranked high by several rankers come first."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, i in enumerate(ranking, start=1):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r)
    return sorted(score, key=lambda i: -score[i])


class Retriever:
    """Search the guidance. Dense and rerank models are loaded lazily (bm25 needs nothing)."""

    def __init__(self, chunks: list[Chunk], embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", candidates: int = 20,
                 device: str = "cpu") -> None:  # fmt: skip
        self.chunks, self.candidates, self.device = chunks, candidates, device
        self.embed_name, self.rerank_name = embed_model, rerank_model
        self.texts = [f"{c.title}. {c.text}" for c in chunks]  # the title carries a lot of meaning
        self.bm25 = BM25(self.texts)
        self._embedder = self._reranker = self._emb = None
        self._lock = threading.Lock()  # one model call at a time (shared by the agent threads)

    # ------------------------------------------------------------------------------------------- models
    def _dense_scores(self, query: str) -> np.ndarray:
        with self._lock:
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self.embed_name, device=self.device)
                emb = np.asarray(self._embedder.encode(self.texts))
                self._emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            q = np.asarray(self._embedder.encode([query]))[0]
        return self._emb @ (q / np.linalg.norm(q))  # cosine similarity

    def _rerank(self, query: str, idx: list[int]) -> list[int]:
        with self._lock:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(self.rerank_name, device=self.device)
            s = np.asarray(self._reranker.predict([(query, self.texts[i]) for i in idx]))
        return [idx[j] for j in np.argsort(-s)]

    # ------------------------------------------------------------------------------------------- search
    def ranking(self, query: str, level: str) -> list[int]:
        if level == "bm25":
            s = self.bm25.scores(query)
            return [int(i) for i in np.argsort(-s)]
        if level == "dense":
            return [int(i) for i in np.argsort(-self._dense_scores(query))]
        if level in ("hybrid", "rerank"):
            fused = rrf([self.ranking(query, "bm25"), self.ranking(query, "dense")])
            if level == "hybrid":
                return fused
            head = self._rerank(query, fused[: self.candidates])
            return head + [i for i in fused if i not in set(head)]
        raise ValueError(f"unknown level {level}; choose among {LEVELS}")

    def search(self, query: str, k: int = 3, level: str = "rerank") -> list[Chunk]:
        return [self.chunks[i] for i in self.ranking(query, level)[:k]]


def evaluate_retrieval(retriever: Retriever, questions: list[dict[str, Any]], levels: list[str],
                       ks: tuple[int, ...] = (1, 3, 5)) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """recall@k and MRR per level; plus, per question and level, the rank of the first correct chunk."""
    ids = [c.id for c in retriever.chunks]
    missing = {g for q in questions for g in q["gold"]} - set(ids)
    if missing:
        raise ValueError(f"gold chunk ids not in the knowledge base: {sorted(missing)}")
    summary, detail = [], []
    for level in levels:
        ranks, secs = [], []
        for q in questions:
            t0 = time.time()
            order = [ids[i] for i in retriever.ranking(q["q"], level)]
            secs.append(time.time() - t0)
            rank = min(order.index(g) + 1 for g in q["gold"])
            ranks.append(rank)
            detail.append({"level": level, "question": q["q"], "gold": q["gold"], "rank": rank, "top1": order[0]})
        r = np.array(ranks)
        summary.append({"level": level, **{f"recall@{k}": float((r <= k).mean()) for k in ks},
                        "mrr": float((1 / r).mean()), "ms_per_query": 1000 * float(np.median(secs))})  # fmt: skip
    return summary, detail
