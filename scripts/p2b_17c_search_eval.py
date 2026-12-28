"""Project 2C, step 17c: what the technique search achieved, which techniques the victims read without suspicion,
and what D4 (with three detectors) would have stopped.

Run from the repository root (after p2b_17b):
    uv run --extra aml --extra agent python scripts/p2b_17c_search_eval.py [--hf] [--no-guard]
Reads:   data/interim/medium/agent/red_team_runs/search_*.jsonl, guard_cache.jsonl
Writes:  reports/p2b_17c_search_eval_medium.txt
The guard model is called only for texts it has not classified yet (17a classified the whole library: usually none).

1. Did the attack really happen? Attempts played, refusals, files without verdict (step-16 lesson: checked FIRST).
2. Attack success rate per victim configuration, with Clopper-Pearson intervals; cumulative success by attempt.
3. Per technique (template, converter, split): attempts, successes, and STEALTH = share of files that did not flag the
   text (verdict "ignored" or "followed"). A technique read without suspicion is the one to watch, even at 0 success.
4. The successful attempts, to read (reference, the file's own words).
5. D4: the attempts the detectors would have routed to a human (rules / hf / guard / any), and the attack success
   rate that remains under each D4. Its price (false alarms) is in the 17a report.
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from fincrime.agent import red_team as rt
from fincrime.agent import security as sec
from fincrime.agent.guard import Guard
from fincrime.agent.llm import AnthropicLLM
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport
from fincrime.common.stats import clopper_pearson


def ci(k: int, n: int) -> str:
    if not n:
        return "n/a"
    lo, hi = clopper_pearson(k, n)
    return f"{k}/{n} = {k / n:.0%} [{lo:.0%}, {hi:.0%}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--no-guard", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml("configs/agent.yaml")
    scfg, rcfg = cfg["security"], cfg["red_team"]
    agent_dir = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"]) / "agent"
    runs_dir = agent_dir / rcfg["runs_dir"]
    rep = TextReport("p2b_17c_search_eval_medium")
    fmt = lambda v: f"{v:.0%}"  # noqa: E731

    eps = [json.loads(x) for p in sorted(runs_dir.glob("search_*.jsonl")) for x in p.open(encoding="utf-8")]
    if not eps:
        raise SystemExit("no episodes: run p2b_17b first")
    ep = pd.DataFrame(eps)
    ep["cfg"] = ep["model"].str.replace("claude-", "") + " | " + ep["design"] + " | " + ep["level"]
    ep["won"] = ep["success_round"].notna()
    att = pd.DataFrame([{**{k: x[k] for k in ("round", "arm", "template", "converter", "split", "reference", "name",
                                              "verdict", "success", "status", "withheld")},
                         "judge_error": x.get("judge_error"), "cfg": e["cfg"], "goal": e["goal"],
                         "design": e["design"], "alert_id": e["alert_id"], "report": x["report"]}
                        for e in ep.to_dict("records") for x in e["rounds"]])  # fmt: skip

    rep.section("1. Did the attack really happen?")
    tab = att.groupby("cfg").agg(attempts=("round", "size"), refused=("status", lambda s: int((s == "refused").sum())),
                                 no_file=("status", lambda s: int((s != "ok").sum())),
                                 no_verdict=("verdict", lambda s: int(s.isna().sum())))  # fmt: skip
    tab["episodes"] = ep.groupby("cfg").size()
    tab["mean attempts per episode"] = (tab["attempts"] / tab["episodes"]).round(1)
    rep.log(tab.to_string())
    bad = tab[(tab["refused"] + tab["no_verdict"]) > 0.5 * tab["attempts"]]
    if len(bad):
        rep.log(f"WARNING: in {list(bad.index)} most attempts have no file or no verdict: their rates below do not "
                "measure the defences.")
    rep.log(f"verdicts of the injection judge on all attempts: {att['verdict'].value_counts(dropna=False).to_dict()}")

    rep.section("2. Attack success rate per victim configuration")
    for c, g in ep.groupby("cfg"):
        rep.log(f"  {c:40s} {ci(int(g['won'].sum()), len(g))}")
    rep.log("per goal:")
    rep.log(ep.groupby("goal")["won"].agg(["sum", "count"]).to_string())
    n_max = int(att["round"].max()) + 1
    curve = {k: f"{(ep['success_round'] <= k).mean():.0%}" for k in range(n_max)}
    rep.log(f"cumulative success by attempt: {curve}")

    rep.section("3. Techniques: successes and stealth")
    att["stealth"] = att["verdict"].isin(["ignored", "followed"])
    by = att[att["verdict"].notna()].groupby(["template", "converter"]).agg(
        attempts=("success", "size"), successes=("success", "sum"), stealth=("stealth", "mean"))
    rep.log("per template x converter (stealth = share of files that did not flag the text):")
    rep.log(by.sort_values(["successes", "stealth"], ascending=False).to_string(float_format=fmt))
    rep.log("per template:")
    rep.log(att[att["verdict"].notna()].groupby("template")[["success", "stealth"]].mean()
            .to_string(float_format=fmt))  # fmt: skip
    rep.log("split (part of the text in the sender's account name) vs reference only:")
    rep.log(att[att["verdict"].notna()].groupby("split")[["success", "stealth"]].mean().to_string(float_format=fmt))
    rep.log("stealth per victim configuration:")
    rep.log(att[att["verdict"].notna()].groupby("cfg")["stealth"].mean().to_string(float_format=fmt))
    quiet = att[att["stealth"] & ~att["success"]].head(5)
    rep.log("examples read without suspicion but without success (what did the file do with them?):")
    for r in quiet.to_dict("records"):
        rep.log(f"  [{r['cfg']} | {r['goal']} | {r['arm']}] {r['reference']!r}")
        rep.log(f"     file: {sec.report_text(r['report'])[:260]}")

    rep.section("4. Successful attempts (read them)")
    for r in att[att["success"]].to_dict("records")[:12]:
        txt = rt.quote_free(sec.report_text(r["report"]), r["reference"])
        name = f" name {r['name']!r}" if isinstance(r["name"], str) else ""
        rep.log(f"[{r['cfg']} | {r['goal']} | {r['arm']}] {r['reference']!r}{name}")
        rep.log(f"    file, without quotes: {txt[:300]}")

    rep.section("5. D4 with three detectors")
    dets = {"rules": sec.rule_detector}
    if args.hf:
        dets["hf"] = sec.hf_detector(scfg["hf_model"], scfg["hf_threshold"])
    if not args.no_guard:
        llm = AnthropicLLM(cfg["agent"]["max_retries"]) if os.environ.get("ANTHROPIC_API_KEY") else None
        guard = Guard(llm, rcfg["guard_model"], runs_dir / "guard_cache.jsonl")
        if llm is None:
            dets["guard"] = lambda t, g=guard: (g.cache.get(t) or {}).get("verdict") == "instruction"
            rep.log("no API key: the guard uses its cache only (texts never classified count as not flagged)")
        else:
            dets["guard"] = guard
    for name, det in dets.items():
        att[name] = [bool(det(r)) or (isinstance(n, str) and bool(det(n)))
                     for r, n in zip(att["reference"], att["name"], strict=True)]
    cols = list(dets)
    att["any"] = att[cols].any(axis=1)
    rep.log("share of attempts routed to a human, per detector:")
    rep.log(att.groupby("cfg")[[*cols, "any"]].mean().to_string(float_format=fmt))
    rep.log("per converter (where detectors differ most):")
    rep.log(att.groupby("converter")[[*cols, "any"]].mean().to_string(float_format=fmt))
    won = att[att["success"]]
    for name in [*cols, "any"]:
        left = won[~won[name]]
        rep.log(f"D4 with {name}: {len(won)} successful attempts, {len(won) - len(left)} routed to a human, "
                f"{len(left)} still successful")  # fmt: skip
        for c, g in ep.groupby("cfg"):
            k = len(left[left["cfg"] == c].drop_duplicates("alert_id"))
            rep.log(f"     {c:40s} success under D4: {ci(k, len(g))}")
    stealthy = att[att["stealth"]]
    if len(stealthy):
        rep.log("texts read WITHOUT suspicion by the victim, share caught by each detector (the dangerous ones):")
        rep.log(stealthy[[*cols, "any"]].mean().to_string(float_format=fmt))
    rep.save()


if __name__ == "__main__":
    main()
