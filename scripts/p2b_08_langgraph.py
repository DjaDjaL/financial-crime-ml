"""Project 2B, step 8 on HI-Medium: our hand-written harness against the same agent in LangGraph.

Run from the repository root, AFTER the two runs of p2b_07b (see the step-8 document, 'what to do'):
    uv run --extra aml --extra agent python scripts/p2b_08_langgraph.py            # comparison + graph drawing
    uv run --extra aml --extra agent python scripts/p2b_08_langgraph.py --hitl     # + human-in-the-loop demo
Reads:   data/interim/medium/agent/runs/test2_<model>_agent_{v2, v2_rerun, v2_lg}.jsonl, labels.parquet
Writes:  reports/p2b_08_langgraph_medium.txt, reports/figures/p2b_08_graph.mmd (Mermaid drawing of the graph)

Sections:
 1. The graph, drawn by LangGraph itself (Mermaid text; paste it in mermaid.live to see it).
 2. Same cases, three runs: harness, harness again, LangGraph. The second harness run measures how much two runs of
    the SAME code disagree (the model is not deterministic); LangGraph only "differs" if it disagrees more than
    that. Agreement = share of identical verdicts, Cohen's kappa (agreement corrected for chance), correlation of
    the confidences; plus accuracy, McNemar test, tokens, cost, seconds per case.
 3. Lines of code of each engine (what the framework costs in code for this loop).
 4. (--hitl) Human in the loop: one case runs until the graph pauses at `interrupt()`; you type the decision in the
    terminal; the graph resumes from its checkpoint and records it. Shows the checkpoint history.
"""

from __future__ import annotations

import argparse
import inspect
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from fincrime.agent import graph_agent, harness
from fincrime.agent.case_store import CaseStore
from fincrime.agent.evaluate import cost_usd
from fincrime.agent.harness import RunResult
from fincrime.agent.llm import AnthropicLLM, ScriptedLLM
from fincrime.agent.tools import ToolBox
from fincrime.agent.tracing import make_tracer
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

MODEL = "claude-sonnet-5-5"
RUNS = {"harness": "v2", "harness again": "v2_rerun", "langgraph": "v2_lg"}


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa for two binary raters: (observed agreement - chance agreement) / (1 - chance agreement)."""
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def load(agent_dir, tag: str, prices: dict) -> pd.DataFrame:  # noqa: ANN001
    path = agent_dir / "runs" / f"test2_{MODEL}_agent_{tag}.jsonl"
    rows = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        rp = r.get("report") or {}
        rows.append({"alert_id": r["alert_id"], "ok": r["status"] == "ok",
                     "escalate": int(rp.get("recommendation") == "escalate"), "confidence": rp.get("confidence"),
                     "tool_calls": len(r["tool_calls"]) - 1, "llm_calls": r["llm_calls"],
                     "input_tokens": r["usage"].get("input_tokens", 0), "seconds": r["seconds"],
                     "cost": cost_usd(r["usage"], prices[MODEL])})  # fmt: skip
    return pd.DataFrame(rows).set_index("alert_id").sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hitl", action="store_true", help="run the human-in-the-loop demo on one case (API call)")
    ap.add_argument("--hitl-model", default="claude-haiku-5-5")
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()
    rep = TextReport("p2b_08_langgraph_medium")
    t0 = time.time()
    cfg = load_yaml("configs/agent.yaml")
    acfg = {**cfg["agent"], "prompt_version": "v2", "tag": "v2_hitl"}
    prices = cfg["budget"]["prices_usd_per_mtok"]
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    cases = pd.read_parquet(agent_dir / "cases.parquet")
    case_id = cases.loc[cases["split"] == "test2", "alert_id"].iloc[0]
    store = CaseStore(agent_dir / cfg["case_store"]["file"])

    # ------------------------------------------------------------------------------------------- 1. the graph
    rep.section("1. The graph (drawn by LangGraph)")
    fake = ScriptedLLM([[{"type": "text", "text": "drawing only"}]])
    res = RunResult(alert_id=case_id, model="none", mode="agent")
    graph, _, _, _ = graph_agent.build_graph(fake, "none", ToolBox(store, case_id), "agent", acfg, res,
                                             make_tracer(False), human_review=True)  # fmt: skip
    mermaid = graph.get_graph().draw_mermaid()
    out = repo_path("reports/figures/p2b_08_graph.mmd")
    out.write_text(mermaid, encoding="utf-8")
    rep.log(mermaid)
    rep.log(f"-> {out.name} (paste into https://mermaid.live to see the drawing)")

    # ------------------------------------------------------------------------------------------- 2. comparison
    rep.section("2. Same 60 test2 cases: harness, harness again, LangGraph (Sonnet 5.5, prompt v2, agent mode)")
    labels = pd.read_parquet(agent_dir / "labels.parquet").set_index("alert_id")["eval_is_laundering"]
    runs = {}
    for name, tag in RUNS.items():
        try:
            runs[name] = load(agent_dir, tag, prices)
        except FileNotFoundError:
            rep.log(f"{name}: run file for tag {tag} not found, skipped (see the commands in the document)")
    rows = []
    for name, d in runs.items():
        y = labels.loc[d.index].to_numpy()
        rows.append({"run": name, "valid": d["ok"].mean(), "accuracy": (d["escalate"].to_numpy() == y).mean(),
                     "escalated": d["escalate"].mean(), "tool_calls": d["tool_calls"].mean(),
                     "llm_calls": d["llm_calls"].mean(), "input_tokens": d["input_tokens"].mean(),
                     "cost_usd": d["cost"].mean(), "seconds": d["seconds"].mean()})  # fmt: skip
    pd.set_option("display.width", 220)
    rep.log(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    names = list(runs)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = runs[names[i]], runs[names[j]]
            ids = a.index.intersection(b.index)
            ea, eb = a.loc[ids, "escalate"].to_numpy(), b.loc[ids, "escalate"].to_numpy()
            y = labels.loc[ids].to_numpy()
            ra, rb = ea == y, eb == y
            k1, k2 = int((ra & ~rb).sum()), int((~ra & rb).sum())
            pairs.append({"pair": f"{names[i]} vs {names[j]}", "same_verdict": (ea == eb).mean(),
                          "kappa": kappa(ea, eb),
                          "corr_confidence": np.corrcoef(a.loc[ids, "confidence"].astype(float),
                                                         b.loc[ids, "confidence"].astype(float))[0, 1],
                          "right_only_first": k1, "right_only_second": k2,
                          "mcnemar_p": binomtest(k1, k1 + k2, 0.5).pvalue if k1 + k2 else 1.0})  # fmt: skip
    if pairs:
        rep.log("agreement between runs (the harness-vs-harness line is the noise floor):")
        rep.log(pd.DataFrame(pairs).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ------------------------------------------------------------------------------------------- 3. code size
    rep.section("3. Lines of code of each engine")

    def loc(*fns) -> int:  # noqa: ANN002
        return sum(len([x for x in inspect.getsource(f).splitlines() if x.strip() and not x.strip().startswith("#")])
                   for f in fns)  # fmt: skip

    shared = loc(harness.start_case, harness.call_model, harness.act)
    rep.log(f"shared building blocks (start_case, call_model, act): {shared} lines")
    rep.log(f"harness loop (run_case): {loc(harness.run_case)} lines")
    rep.log(f"LangGraph (build_graph + run_case_graph): {loc(graph_agent.build_graph, graph_agent.run_case_graph)} "
            "lines, of which the human-review node and the checkpointer come for free in the framework")  # fmt: skip

    # ------------------------------------------------------------------------------------------- 4. HITL demo
    if args.hitl:
        from langgraph.types import Command

        rep.section(f"4. Human in the loop on {case_id} ({args.hitl_model})")
        tracer = make_tracer(args.trace)
        res = RunResult(alert_id=case_id, model=args.hitl_model, mode="agent", tag="v2_hitl", engine="langgraph")
        graph, initial, config, _ = graph_agent.build_graph(AnthropicLLM(cfg["agent"]["max_retries"]), args.hitl_model,
                                                            ToolBox(store, case_id), "agent", acfg, res, tracer,
                                                            human_review=True)  # fmt: skip
        out1 = graph.invoke(initial, config)
        pause = out1.get("__interrupt__")
        if not pause:
            rep.log(f"the graph ended without reaching the review (status {res.status}); nothing to approve")
        else:
            payload = pause[0].value
            rep.log("the graph PAUSED at interrupt(); payload shown to the reviewer:")
            rep.log(json.dumps(payload, indent=1)[:1500])
            snap = graph.get_state(config)
            rep.log(f"saved state: next node {snap.next}, {len(snap.values['messages'])} messages checkpointed")
            answer = ""
            while answer not in ("escalate", "close"):
                answer = input("Your decision for this alert (escalate / close): ").strip().lower()
            note = input("A short note (optional): ").strip()
            graph.invoke(Command(resume={"decision": answer, "note": note, "reviewer": "level-2"}), config)
            history = list(graph.get_state_history(config))
            rep.log(f"resumed from the checkpoint; recorded human decision: {res.report.get('human_decision')}")
            rep.log(f"checkpoints saved for this case: {len(history)} (one after each node: the run can be "
                    "replayed or resumed from any of them)")  # fmt: skip
        tracer.flush()
    store.close()
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
