"""Project 2B, step 9 on HI-Medium: RAG over the bank's guidance, measured as retrieval, then inside the agent.

Run from the repository root:
    uv run --extra aml --extra agent --extra rag python scripts/p2b_09_rag.py        # retrieval evaluation (free)
Then the agent runs with the guidance tool (see the step-9 document), then this script again for usage statistics,
and p2b_07c_compare.py for the decision metrics (tag v2_rag).
Reads:   knowledge/aml/*.md, knowledge/aml/eval_questions.yaml, (optional) agent runs *_v2_rag.jsonl
Writes:  reports/p2b_09_rag_medium.txt

Sections:
 1. The knowledge base: chunks per document (one chunk = one '##' section, id '<file>#<heading slug>').
 2. Retrieval quality at four levels (bm25, dense, hybrid, rerank): recall@1/3/5, MRR, milliseconds per query, on
    30 questions written with other words than the guidance. Then the questions the best level still misses.
 3. Two example searches, top 3 at each level, to SEE what each level brings.
 4. (if the agent runs exist) How the agent used the tool: share of investigations that searched, searches per
    investigation, most retrieved passages, example queries. Decision quality: p2b_07c_compare.py.
"""

from __future__ import annotations

import collections
import json
import time

import pandas as pd
import yaml

from fincrime.agent.rag import LEVELS, Retriever, evaluate_retrieval, load_chunks
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport


def main() -> None:
    rep = TextReport("p2b_09_rag_medium")
    t0 = time.time()
    cfg = load_yaml("configs/agent.yaml")
    rc = cfg["rag"]
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])

    rep.section("1. Knowledge base")
    chunks = load_chunks(repo_path(rc["folder"]))
    kb = pd.DataFrame([{"doc": c.doc, "words": len(c.text.split())} for c in chunks])
    rep.log(kb.groupby("doc")["words"].agg(chunks="size", words="sum", median_words="median").to_string())
    rep.log(f"{len(chunks)} chunks in total")

    rep.section("2. Retrieval quality (30 questions, other words than the guidance)")
    questions = yaml.safe_load(repo_path(rc["eval_questions"]).read_text(encoding="utf-8"))
    retriever = Retriever(chunks, rc["embed_model"], rc["rerank_model"], rc["candidates"], rc["device"])
    retriever.ranking("warm-up", "rerank")  # load both models before timing
    summary, detail = evaluate_retrieval(retriever, questions, LEVELS)
    rep.log(pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    d = pd.DataFrame(detail)
    best = max(summary, key=lambda s: (s["recall@3"], s["mrr"]))["level"]
    miss = d[(d["level"] == best) & (d["rank"] > 3)]
    rep.log(f"best level: {best}; questions it still misses in the top 3: {len(miss)}")
    for row in miss.itertuples():
        rep.log(f"  rank {row.rank}: {row.question} | gold {row.gold} | top1 {row.top1}")
    gained = d.pivot_table(index="question", columns="level", values="rank")
    rep.log("questions found in the top 3 by rerank but not by bm25: "
            f"{int(((gained['rerank'] <= 3) & (gained['bm25'] > 3)).sum())}; the reverse: "
            f"{int(((gained['bm25'] <= 3) & (gained['rerank'] > 3)).sum())}")  # fmt: skip

    rep.section("3. Two example searches")
    examples = ["Should I phone the client to ask about this transfer?",
                "The beneficiary forwarded the same sum the next day, leaving almost nothing on the account."]
    for q in examples:
        rep.log(f"query: {q}")
        for level in LEVELS:
            rep.log(f"  {level:6s}: " + " | ".join(c.id for c in retriever.search(q, 3, level)))

    rep.section("4. How the agent used the tool (runs tagged v2_rag)")
    runs = sorted((interim / "agent" / "runs").glob("*_v2_rag.jsonl"))
    if not runs:
        rep.log("no run with the guidance tool yet (see the commands in the step-9 document)")
    for path in runs:
        rs = [json.loads(line) for line in path.open(encoding="utf-8")]
        searches = [[c for c in r["tool_calls"] if c["tool"] == "search_guidance"] for r in rs]
        used = sum(bool(s) for s in searches)
        passages = collections.Counter(g for r in rs for g in r.get("guidance", []))
        rep.log(f"{path.name}: {len(rs)} investigations, {used} used the guidance ({used / max(1, len(rs)):.0%}), "
                f"{sum(map(len, searches)) / max(1, len(rs)):.2f} searches per investigation")  # fmt: skip
        rep.log("  most retrieved passages: " + ", ".join(f"{k} ({v})" for k, v in passages.most_common(6)))
        examples = [c["args"].get("query") for s in searches for c in s][:5]
        rep.log("  example queries: " + " | ".join(str(e) for e in examples))
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
