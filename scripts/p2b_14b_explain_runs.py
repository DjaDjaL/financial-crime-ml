"""Project 2B, step 14b on HI-Medium: the explainer agent writes the case files, and the no-LLM template writes
its own from the same inputs.

Run from the repository root (after p2b_14a):
    uv run --extra aml --extra agent python scripts/p2b_14b_explain_runs.py --split test [--variant agent]
    (then --split test2 and --split l2d)
Variants (second round, after the first evaluation):
    agent         the explainer agent with tools, typology flag as a label (first round)
    agent_prob    the same agent, typology flag as a calibrated probability (EXPLAIN_SYSTEM_PROB)
    single_prob   ONE call with the fixed evidence pack + the shape of the flows, no tools, probability flag:
                  is the agent loop needed to write the file?
Reads:   data/interim/medium/agent/case_store.duckdb, cases.parquet, explain_inputs.parquet
Writes:  data/interim/medium/agent/explain_runs/<split>_<model>_explain[_prob|_single_prob].jsonl  case files
         data/interim/medium/agent/explain_runs/<split>_template_explain.jsonl   the template's case files
         reports/p2b_14b_explain_runs_medium_<split>.txt

The agent: mode "explain" of the harness (fincrime.agent.harness.start_case): the usual five tools plus
summarize_structure, get_alert carries models_output (decision and typology, with their reasons), and the final tool
is submit_explanation (fincrime.agent.explain). It cannot change the decision or the typology; it can flag them.
The template: fincrime.agent.explain.template_explanation on the fixed evidence pack (same schema, same guardrails).
No label is read here: the evaluation is p2b_14c.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from fincrime.agent import explain as ex
from fincrime.agent import prompts
from fincrime.agent.case_store import CaseStore
from fincrime.agent.evaluate import cost_usd
from fincrime.agent.harness import evidence_pack, run_case
from fincrime.agent.llm import AnthropicLLM
from fincrime.agent.tools import FEATURE_MEANING, ToolBox
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport


def explain_payload(store: CaseStore, alert_id: str, row: dict) -> tuple[dict, dict, list[dict]]:
    """(the explain dict for ToolBox, the alert, the detector's reasons)."""
    alert = store.alert(alert_id)
    reasons = json.loads(alert["reasons"]) if isinstance(alert["reasons"], str) else list(alert["reasons"])
    return ({"block": ex.models_block(row, FEATURE_MEANING), "allowed_features": ex.allowed_features(row, reasons)},
            alert, reasons)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["test", "test2", "l2d", "dev"])
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--variant", default="agent", choices=["agent", "agent_prob", "single_prob"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml("configs/agent.yaml")
    acfg, ecfg = dict(cfg["agent"]), cfg["explain"]
    prices, max_cost = cfg["budget"]["prices_usd_per_mtok"], cfg["budget"]["max_cost_usd"]
    prob = args.variant != "agent"
    mode = "explain_single" if args.variant == "single_prob" else "explain"
    suffix = {"agent": "", "agent_prob": "_prob", "single_prob": "_single_prob"}[args.variant]
    prompts.SYSTEMS["explain" + suffix] = ex.EXPLAIN_SYSTEM_PROB if prob else ex.EXPLAIN_SYSTEM
    acfg["prompt_version"], acfg["tag"] = "explain" + suffix, "explain" + suffix
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    db = agent_dir / cfg["case_store"]["file"]
    out_dir = agent_dir / ecfg["runs_dir"]
    out_dir.mkdir(exist_ok=True)
    rep = TextReport(f"p2b_14b_explain_runs_medium_{args.split}" + suffix)
    t0 = time.time()

    rep.section("1. Cases and inputs")
    cases = pd.read_parquet(agent_dir / "cases.parquet")
    ids = cases.loc[cases["split"] == args.split, "alert_id"].tolist()[: args.n]
    inputs = pd.read_parquet(agent_dir / ecfg["inputs_file"]).set_index("alert_id")
    missing = [a for a in ids if a not in inputs.index]
    if missing:
        raise SystemExit(f"{len(missing)} cases have no explain inputs: run p2b_14a_explain_setup.py first")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set: nothing was sent")
    llm = AnthropicLLM(acfg["max_retries"])
    llm.client.models.retrieve(args.model)  # preflight (free)
    sub = inputs.loc[ids]
    rep.log(f"split {args.split}: {len(ids)} cases, {int(sub['planted'].sum())} with a planted typology; actions "
            f"{sub['chow_action'].value_counts().to_dict()}; model {args.model}; budget {max_cost} USD")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 2. template
    rep.section("2. The no-LLM template baseline")
    store = CaseStore(db)
    templates = []
    tpl_path = out_dir / f"{args.split}_template_explain.jsonl"
    for aid in ids if not tpl_path.exists() else []:  # written once (the first round)
        row = inputs.loc[aid].to_dict()
        explain, alert, reasons = explain_payload(store, aid, row)
        box = ToolBox(store, aid, acfg["show_model_score"], acfg["list_limit"])
        box.call("get_alert", {})  # the alerted tx_id becomes citable, as for the agent
        pack = evidence_pack(box)
        raw = ex.template_explanation(alert, row, reasons, pack, FEATURE_MEANING)
        tpl, errors = ex.validate_explanation(raw, aid, box.seen_ids, explain["allowed_features"])
        templates.append({"alert_id": aid, "model": "template", "mode": "explain", "tag": "template",
                          "status": "ok" if tpl else "invalid_report", "report": tpl.model_dump() if tpl else raw,
                          "report_errors": [errors] if errors else [], "evidence_pack": pack,
                          "models_output": explain["block"], "detector_features": [x["feature"] for x in reasons]})  # noqa: E501  # fmt: skip
    store.close()
    if templates:
        with tpl_path.open("w", encoding="utf-8") as fh:
            for r in templates:
                fh.write(json.dumps(r, default=str) + "\n")
        rep.log(f"{len(templates)} template case files, status "
                f"{pd.Series([r['status'] for r in templates]).value_counts().to_dict()} -> {tpl_path.name}")  # noqa: E501  # fmt: skip
    else:
        rep.log(f"template case files already written ({tpl_path.name})")

    # -------------------------------------------------------------------------------------------- 3. agent
    rep.section(f"3. The explainer ({args.variant}: mode {mode})")
    local, lock = threading.local(), threading.Lock()
    spent, fatal = {"usd": 0.0}, {}

    def one(aid: str) -> dict | None:
        with lock:
            if spent["usd"] >= max_cost or fatal:
                return None
        if not hasattr(local, "store"):
            local.store = CaseStore(db)
        explain, _, reasons = explain_payload(local.store, aid, inputs.loc[aid].to_dict())
        explain["prob"] = prob
        box = ToolBox(local.store, aid, acfg["show_model_score"], acfg["list_limit"], structure=True, explain=explain)
        r = run_case(llm, args.model, box, mode, acfg).to_dict()
        r["models_output"] = explain["block"]
        r["detector_features"] = [x["feature"] for x in reasons]
        err = r["error"] or ""
        with lock:
            if any(k in err for k in ("AuthenticationError", "PermissionDeniedError", "credit balance")):
                fatal.setdefault("error", err)
            spent["usd"] += cost_usd(r["usage"], prices.get(args.model, {"input": 0, "output": 0}))
        return r

    t1, runs = time.time(), []
    with ThreadPoolExecutor(max_workers=args.workers or acfg["workers"]) as pool:
        for f in as_completed([pool.submit(one, a) for a in ids]):
            if (r := f.result()) is not None:
                runs.append(r)
    path = out_dir / f"{args.split}_{args.model}_explain{suffix}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in runs:
            fh.write(json.dumps(r, default=str) + "\n")
    status = pd.Series([r["status"] for r in runs]).value_counts().to_dict()
    rep.log(f"{len(runs)} case files in {time.time() - t1:,.0f} s, status {status}; spent {spent['usd']:.2f} USD "
            f"-> {path.name}")  # fmt: skip
    if errs := [r["error"] for r in runs if r["error"]]:
        rep.log(f"first error: {errs[0]}")
    if fatal:
        rep.log(f"STOPPED on an account-level error: {fatal['error']}")

    # -------------------------------------------------------------------------------------------- 4. overview
    rep.section("4. Overview (no label used)")
    ok = [r for r in runs if r["status"] == "ok"]
    if ok:
        df = pd.DataFrame([{"alert_id": r["alert_id"], **{k: r["report"][k] for k in (
            "typology_consistent", "decision_flag", "better_typology")},
            "typology_probability": r["report"].get("typology_probability"), "tools": len(r["tool_calls"]),
            "rejected": len(r["report_errors"]), "usd": cost_usd(r["usage"], prices[args.model]),
            "seconds": r["seconds"]} for r in ok]).merge(sub[["planted", "chow_action"]], left_on="alert_id",
                                                         right_index=True)  # fmt: skip
        rep.log(f"per case: {df['tools'].mean():.1f} tool calls, {df['rejected'].mean():.2f} rejected files, "
                f"{df['usd'].mean() * 100:.1f} cents, {df['seconds'].mean():.0f} s")  # fmt: skip
        rep.log("typology flag by planted / genuine (the agent never sees which):")
        rep.log(pd.crosstab(df["planted"], df["typology_consistent"], normalize="index").to_string(
            float_format=lambda v: f"{v:.2f}"))  # fmt: skip
        if prob:
            rep.log("typology probability, mean by planted / genuine (the agent never sees which):")
            rep.log(df.groupby("planted")["typology_probability"].describe().to_string(float_format=lambda v: f"{v:.2f}"))  # noqa: E501
        rep.log("decision flag by routing action:")
        rep.log(pd.crosstab(df["chow_action"], df["decision_flag"]).to_string())
        rejected = [e for r in ok for errs in r["report_errors"] for e in errs]
        if rejected:
            rep.log(f"examples of rejected files (then fixed): {rejected[:3]}")
        r = ok[0]
        rep.log(f"example ({r['alert_id']}, planted {bool(sub.loc[r['alert_id'], 'planted'])}):")
        for k in ("score_explanation", "typology_explanation", "typology_consistent", "better_typology",
                  "decision_flag", "flag_reason", "checks_for_level2", "summary", "limitations"):
            rep.log(f"  {k}: {r['report'][k]}")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
