"""Project 2B, step 7b on HI-Medium: the investigation agent, single call vs custom harness, Haiku vs Sonnet.

Run from the repository root (after 7a). Three ways, from free to full:
    uv run --extra aml --extra agent python scripts/p2b_07b_agent_runs.py --dry-run            # no API: plumbing
    uv run --extra aml --extra agent python scripts/p2b_07b_agent_runs.py --n 2 --models claude-haiku-5-5
    uv run --extra aml --extra agent python scripts/p2b_07b_agent_runs.py                      # 60 test cases
Needs the ANTHROPIC_API_KEY environment variable (except --dry-run). Prompts are tuned on --split dev only.
Step 7 v2 options: --prompt v2, --no-model-score (hide the model probability and reasons), --lookahead 48 (hours of
history visible after the alert), --tag (label; default built from the options, e.g. v2_noscore).
Step 11 option: --engine maker_checker (with --prompt v2 --modes agent): an investigator agent and a reviewer agent
in a LangGraph graph (src/fincrime/agent/multi_agent.py); tag gets "_mc"; --reviewer-model to use another model for
the reviewer (the cost estimate then uses the investigator's price for both).
Step 12 options (learning to defer; after p2b_12a): --past-cases (the find_past_cases tool over the validation
alerts with known outcomes; tag "_past"), --model-card (the model card of knowledge/model_card/ in the system prompt;
tag "_card"); both need --prompt v2. --split l2d = 200 validation alerts at the real mix (drawn on first use), used
to learn WHEN to trust the agent (p2b_12b), never to design prompts.
Step 13 options (typology; --typology-hint needs p2b_13_typology first): --structure (the summarize_structure
tool: the shape of the flows around the two accounts; tag "_struct"), --typology-hint (get_alert shows the guess of
a typology classifier trained on past laundering; tag "_hint"); both on top of prompt v2, combinable with step 12.
Step 9 option: --rag (with --prompt v2: the agent gets the search_guidance tool over knowledge/aml; tag gets "_rag";
needs --extra rag).
Step 8 options: --engine langgraph (the same agent as a LangGraph graph; tag gets "_lg"), --trace (Langfuse traces
and scores; needs LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL in the environment).
Writes:  data/interim/medium/agent/runs/<split>_<model>_<mode>_<tag>.jsonl   full trajectories (SFT data later)
         data/interim/medium/agent/scores_<split>_<tag>.csv
         reports/p2b_07b_agent_medium_<split>_<tag>.txt (or ..._dryrun.txt)

Sections:
 1. Cases, models, modes, budget.
 2. The runs: every (model, mode) pair on the same cases, in parallel threads (one DuckDB connection per thread),
    with a running cost estimate; new cases stop starting once the budget in configs/agent.yaml is reached.
 3. Evaluation against the truth (labels.parquet, read only here) and the LightGBM-alone reference.
 4. Two example reports, to read.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from fincrime.agent.case_store import CaseStore
from fincrime.agent.evaluate import cost_usd, evaluate_runs
from fincrime.agent.harness import run_case
from fincrime.agent.llm import AnthropicLLM, ScriptedLLM
from fincrime.agent.tools import ToolBox
from fincrime.agent.tracing import make_tracer
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

REAL_SHARE = 0.591  # precision of the test alerts (step 6): the real share of laundering among alerts


def ensure_test2(agent_dir, seed: int = 43, n: int = 60) -> None:
    """Add a second, fresh test sample to cases.parquet (once): prompt v2 was designed after looking at the v1 results
    on the first test sample, so the honest comparison of v1 and v2 is on cases nobody has looked at."""
    cases = pd.read_parquet(agent_dir / "cases.parquet")
    if (cases["split"] == "test2").any():
        return
    lab = pd.read_parquet(agent_dir / "labels.parquet")
    pool = lab[lab["alert_id"].str.startswith("T-") & ~lab["alert_id"].isin(cases["alert_id"])]
    rng = np.random.default_rng(seed)
    pos = rng.choice(pool.loc[pool["eval_is_laundering"] == 1, "alert_id"].to_numpy(), n // 2, replace=False)
    neg = rng.choice(pool.loc[pool["eval_is_laundering"] == 0, "alert_id"].to_numpy(), n - n // 2, replace=False)
    new = pd.DataFrame({"alert_id": rng.permutation(np.r_[pos, neg]), "split": "test2"})
    pd.concat([cases, new], ignore_index=True).to_parquet(agent_dir / "cases.parquet", index=False)


def ensure_l2d(agent_dir, n: int, seed: int) -> None:
    """Add n validation alerts NOT already used, at the real mix (random, not stratified), as split 'l2d' (once):
    step 12 learns on them when the agent's opinion should change the routing, before testing on test / test2."""
    cases = pd.read_parquet(agent_dir / "cases.parquet")
    if (cases["split"] == "l2d").any():
        return
    lab = pd.read_parquet(agent_dir / "labels.parquet")
    pool = lab.loc[lab["alert_id"].str.startswith("V-") & ~lab["alert_id"].isin(cases["alert_id"]), "alert_id"]
    ids = np.random.default_rng(seed).choice(pool.to_numpy(), n, replace=False)
    pd.concat([cases, pd.DataFrame({"alert_id": ids, "split": "l2d"})], ignore_index=True).to_parquet(
        agent_dir / "cases.parquet", index=False)


def dry_script(messages):
    """Fake model for --dry-run: one profile call, then a report citing the alert transaction."""
    first = messages[0]["content"]
    alert = json.loads(first[first.index("{"): first.index("}\n") + 1]) if "{" in first else {}
    if len(messages) == 1 and "EVIDENCE PACK" not in first:
        return [{"type": "tool_use", "id": "t1", "name": "get_account_profile", "input": {"account": alert["sender"]}}]
    return [{"type": "tool_use", "id": "t2", "name": "submit_report", "input": {
        "alert_id": alert["alert_id"], "recommendation": "escalate", "confidence": 0.5, "typology": "NONE",
        "indicators": ["dry run"], "evidence": [{"tx_id": alert["tx_id"], "observation": "the alerted payment"}],
        "summary": "Dry run: this report only checks that the pipeline works end to end, no model was called.",
        "limitations": "none"}}]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "dev", "test2", "l2d"],
                    help="test2 = 60 FRESH test alerts (30 / 30), drawn on first use, never used to design prompts")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--modes", nargs="*", default=["single", "agent"])
    ap.add_argument("--n", type=int, default=None, help="only the first n cases")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2"], help="system prompt version (prompts.py)")
    ap.add_argument("--no-model-score", action="store_true", help="hide the model probability and reasons")
    ap.add_argument("--lookahead", type=float, default=None, help="hours of history visible AFTER the alert")
    ap.add_argument("--tag", default=None, help="experiment label in file names (default: prompt + variants)")
    ap.add_argument("--engine", default="harness", choices=["harness", "langgraph", "maker_checker"],
                    help="step 8: our own loop (harness) or the same agent as a LangGraph graph")
    ap.add_argument("--trace", action="store_true", help="step 8: send traces and scores to Langfuse")
    ap.add_argument("--rag", action="store_true", help="step 9: search_guidance tool (prompt v2_rag)")
    ap.add_argument("--past-cases", action="store_true", help="step 12: find_past_cases tool (prompt v2_past)")
    ap.add_argument("--model-card", action="store_true", help="step 12: model card in the system prompt (v2_card)")
    ap.add_argument("--structure", action="store_true", help="step 13: summarize_structure tool")
    ap.add_argument("--typology-hint", action="store_true", help="step 13: typology classifier guess in get_alert")
    ap.add_argument("--reviewer-model", help="step 11: model of the reviewer agent (default: same as investigator)")
    args = ap.parse_args()

    cfg = load_yaml("configs/agent.yaml")
    acfg, prices, max_cost = dict(cfg["agent"]), cfg["budget"]["prices_usd_per_mtok"], cfg["budget"]["max_cost_usd"]
    lookahead = cfg["case_store"]["lookahead_hours"] if args.lookahead is None else args.lookahead
    if args.no_model_score:
        acfg["show_model_score"] = False
    tag = args.tag or args.prompt + ("_noscore" if args.no_model_score else "") + (
        f"_look{lookahead:g}" if lookahead else "") + ("_lg" if args.engine == "langgraph" else "") + (
        "_mc" if args.engine == "maker_checker" else "")  # fmt: skip
    if args.rag:  # step 9: prompt v2 + one paragraph about the guidance tool; agent mode only
        if args.prompt != "v2":
            raise SystemExit("--rag is defined on top of prompt v2: add --prompt v2")
        tag += "_rag"
    extras = args.past_cases or args.model_card or args.structure or args.typology_hint  # steps 12 and 13
    if extras:
        if args.prompt != "v2" or args.rag or args.engine == "maker_checker":
            raise SystemExit("--past-cases / --model-card / --structure / --typology-hint are defined on top of prompt "
                             "v2, without --rag or maker_checker")  # fmt: skip
        suffix = ("_card" if args.model_card else "") + ("_past" if args.past_cases else "") + (
            "_struct" if args.structure else "") + ("_hint" if args.typology_hint else "")  # fmt: skip
        tag += suffix
    acfg["prompt_version"], acfg["tag"] = ("v2_rag" if args.rag else args.prompt), tag
    if extras:
        from fincrime.agent import prompts

        card = repo_path(cfg["defer"]["model_card"]).read_text(encoding="utf-8") if args.model_card else None
        version = "v2" + suffix
        prompts.SYSTEMS[version] = prompts.build_system(past_cases=args.past_cases, model_card=card,
                                                        structure=args.structure, typology_hint=args.typology_hint)
        acfg["prompt_version"] = version
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    db = agent_dir / cfg["case_store"]["file"]
    rep = TextReport("p2b_07b_agent_medium" + ("_dryrun" if args.dry_run else f"_{args.split}_{tag}"))
    t0 = time.time()

    # -------------------------------------------------------------------------------------------- 1. setup
    rep.section("1. Cases, models, modes, budget")
    if args.split == "test2":
        ensure_test2(agent_dir)
    if args.split == "l2d":
        ensure_l2d(agent_dir, cfg["defer"]["l2d_cases"], cfg["defer"]["l2d_seed"])
    cases = pd.read_parquet(agent_dir / "cases.parquet")
    ids = cases.loc[cases["split"] == args.split, "alert_id"].tolist()[: args.n]
    models = args.models or acfg["models"]
    if args.dry_run:
        llm, models = ScriptedLLM(dry_script), ["dry-run"]
        prices = {"dry-run": {"input": 0.0, "output": 0.0}}
    else:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set (see the step-7 document, 'what to do'): nothing was sent")
        llm = AnthropicLLM(acfg["max_retries"])
        # preflight: one free call per model (model metadata). A bad key or model id stops here, before 240 runs.
        for model in models:
            try:
                llm.client.models.retrieve(model)
            except Exception as e:  # noqa: BLE001
                raise SystemExit(f"preflight failed for {model}: {type(e).__name__}: {e}\n"
                                 "-> check the key (step-7 document, 'what to do') and the model id") from e
    workers = args.workers or acfg["workers"]
    retriever = None
    if args.rag:
        from fincrime.agent.rag import Retriever, load_chunks

        rc = cfg["rag"]
        retriever = Retriever(load_chunks(repo_path(rc["folder"])), rc["embed_model"], rc["rerank_model"],
                              rc["candidates"], rc["device"])  # fmt: skip
    bank = None
    if args.past_cases:  # read-only numpy arrays, shared by the threads
        from fincrime.agent.past_cases import PastCaseBank

        d = cfg["defer"]
        bank = PastCaseBank(pd.read_parquet(agent_dir / d["bank_file"]), pd.read_parquet(agent_dir / d["vectors_file"]),
                            d["outcome_delay_hours"], d["k_similar"])  # fmt: skip
        rep.log(f"past-case bank: {len(bank.bank):,} validation alerts, outcome delay {d['outcome_delay_hours']} h")
    hints: dict[str, list] = {}
    if args.typology_hint:  # step 13: written by p2b_13_typology.py
        h = pd.read_parquet(agent_dir / cfg["typology"]["hints_file"])
        hints = {a: json.loads(t) for a, t in zip(h["alert_id"], h["hint"], strict=True)}
        missing = [a for a in ids if a not in hints]
        if missing:
            raise SystemExit(f"{len(missing)} cases have no typology hint: run p2b_13_typology.py first")
    tracer = make_tracer(args.trace and not args.dry_run)
    if args.engine == "maker_checker":  # step 11: investigator + reviewer agents (agent mode, prompt v2)
        if args.prompt != "v2" or any(m != "agent" for m in args.modes):
            raise SystemExit("--engine maker_checker needs --prompt v2 and --modes agent")
        from fincrime.agent.multi_agent import run_case_maker_checker as engine

        if args.reviewer_model:
            acfg["reviewer_model"] = args.reviewer_model
    elif args.engine == "langgraph":
        from fincrime.agent.graph_agent import run_case_graph as engine
    else:
        engine = run_case
    rep.log(f"split {args.split}: {len(ids)} cases; models {models}; modes {args.modes}; {workers} threads; "
            f"budget {max_cost} USD (estimate at list prices)")  # fmt: skip
    rep.log(f"tag {tag}: prompt {args.prompt}, model score shown {acfg['show_model_score']}, "
            f"lookahead {lookahead:g} h, engine {args.engine}, Langfuse tracing {tracer.enabled}")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 2. runs
    rep.section("2. Runs")
    local, lock = threading.local(), threading.Lock()
    spent = {"usd": 0.0}
    fatal: dict[str, str] = {}  # account-level errors (key, credits, permission): stop the whole run
    runs_dir = agent_dir / "runs"
    runs_dir.mkdir(exist_ok=True)

    def one(alert_id: str, model: str, mode: str) -> dict | None:
        with lock:
            if spent["usd"] >= max_cost or fatal:
                return None
        if not hasattr(local, "store"):
            local.store = CaseStore(db)
        box = ToolBox(local.store, alert_id, acfg["show_model_score"], acfg["list_limit"], lookahead, retriever,
                      cfg.get("rag", {}).get("level", "rerank"), cfg.get("rag", {}).get("top_k", 3), bank,
                      args.structure, hints.get(alert_id))  # fmt: skip
        r = engine(llm, model, box, mode, acfg, tracer).to_dict()
        err = r["error"] or ""
        if any(k in err for k in ("AuthenticationError", "PermissionDeniedError", "credit balance")):
            with lock:
                fatal.setdefault("error", err)
        with lock:
            spent["usd"] += cost_usd(r["usage"], prices.get(model, {"input": 0, "output": 0}))
        return r

    all_runs = []
    for model in models:
        for mode in args.modes:
            t1, runs = time.time(), []
            with ThreadPoolExecutor(max_workers=1 if args.dry_run else workers) as pool:
                futures = [pool.submit(one, a, model, mode) for a in ids]
                for f in as_completed(futures):
                    if (r := f.result()) is not None:
                        runs.append(r)
            path = runs_dir / f"{args.split}_{model}_{mode}_{tag}.jsonl"
            with path.open("w", encoding="utf-8") as fh:
                for r in runs:
                    fh.write(json.dumps(r, default=str) + "\n")
            status = pd.Series([r["status"] for r in runs]).value_counts().to_dict()
            rep.log(f"{model} / {mode}: {len(runs)} runs in {time.time() - t1:,.0f} s, status {status}; "
                    f"spent so far {spent['usd']:.2f} USD -> {path.name}")  # fmt: skip
            errs = [r["error"] for r in runs if r["error"]]
            if errs:
                rep.log(f"   first error: {errs[0]}")
            all_runs += runs
            if fatal:
                break
        if fatal:
            break
    if fatal:
        rep.log(f"STOPPED on an account-level error (no more cases started): {fatal['error']}")
    if spent["usd"] >= max_cost:
        rep.log(f"BUDGET REACHED ({max_cost} USD): some cases were not run")

    # -------------------------------------------------------------------------------------------- 3. evaluation
    rep.section("3. Evaluation against the truth")
    labels = pd.read_parquet(agent_dir / "labels.parquet")
    parts = []
    for f, prefix in (("alerts_valid.parquet", "V-"), ("alerts_test.parquet", "T-")):
        a = pd.read_parquet(interim / f, columns=["tx_id", "probability"])
        parts.append(a.assign(alert_id=prefix + a["tx_id"].astype(str)))
    alerts = pd.concat(parts, ignore_index=True)
    per, summary = evaluate_runs(all_runs, labels, alerts, prices, REAL_SHARE)
    pd.set_option("display.width", 250)
    cols1 = ["model", "mode", "cases", "valid_reports", "accuracy", "acc_ci_low", "acc_ci_high", "precision", "recall",
             "f1", "precision_at_real_mix", "auc_confidence", "typology_hit_on_patterns"]  # fmt: skip
    cols2 = ["model", "mode", "rejected_per_case", "invented_citation_cases", "tool_calls", "llm_calls",
             "input_tokens", "output_tokens", "cost_usd_per_case", "seconds_per_case"]  # fmt: skip
    rep.log("decision quality (escalate vs truth; real mix = 59 % laundering among alerts):")
    rep.log(summary[[c for c in cols1 if c in summary]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    rep.log("reliability and cost (per case):")
    rep.log(summary.dropna(subset=["tool_calls"])[cols2].to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    if tracer.enabled:  # the truth becomes a score on each Langfuse trace: filter "wrong decisions" in the UI
        tids = {(r["alert_id"], r["model"], r["mode"]): r.get("trace_id") for r in all_runs}
        for row in per[per["status"] == "ok"].itertuples():
            tid = tids.get((row.alert_id, row.model, row.mode))
            tracer.score(tid, "decision_correct", float(row.escalate == row.eval_is_laundering))
            tracer.score(tid, "confidence", float(row.confidence))
        tracer.flush()
        rep.log("Langfuse: traces and scores (decision_correct, confidence) sent")
    per.to_csv(agent_dir / f"scores_{args.split}_{'dryrun' if args.dry_run else tag}.csv", index=False)

    # -------------------------------------------------------------------------------------------- 4. examples
    rep.section("4. Example reports")
    ok = per[per["status"] == "ok"]
    for title, m in (("escalated, truly laundering", (ok["escalate"] == 1) & (ok["eval_is_laundering"] == 1)),
                     ("closed, not laundering", (ok["escalate"] == 0) & (ok["eval_is_laundering"] == 0)),
                     ("wrong decision", ok["escalate"] != ok["eval_is_laundering"])):  # fmt: skip
        if m.any():
            row = ok[m].iloc[0]
            r = next(x for x in all_runs if x["alert_id"] == row["alert_id"] and x["model"] == row["model"]
                     and x["mode"] == row["mode"])  # fmt: skip
            rp = r["report"]
            rep.log(f"--- {title}: {row['alert_id']} ({row['model']}, {row['mode']}), truth "
                    f"{int(row['eval_is_laundering'])}, pattern {row['eval_pattern_type']}")  # fmt: skip
            rep.log(f"recommendation {rp['recommendation']} (confidence {rp['confidence']}), typology {rp['typology']}")
            rep.log(f"tools: {[c['tool'] for c in r['tool_calls']]}")
            rep.log("indicators: " + " | ".join(rp["indicators"]))
            rep.log("summary: " + rp["summary"])
    rep.log(f"run time: {time.time() - t0:,.0f} s; estimated spend {spent['usd']:.2f} USD")
    rep.save()


if __name__ == "__main__":
    main()
