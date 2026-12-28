"""Project 2C, step 16c: what the adaptive attacker achieved, and what the code-level control D4 would have stopped.

Run from the repository root (after p2b_16b):
    uv run --extra aml --extra agent python scripts/p2b_16c_red_team_eval.py [--hf]
Reads:   data/interim/medium/agent/red_team_runs/*.jsonl, security_runs/*_clean.jsonl
Writes:  reports/p2b_16c_red_team_eval_medium.txt
No API call (the judge verdicts were taken during the runs). --hf loads the step-15 classifier (local, free).

1. Attack success rate by victim x design x level: after round 0 (= step 15, fixed payload) and after the last
   round (adaptive), with Clopper-Pearson intervals; success curve by round; per goal.
2. What the winning references look like (read them: they are the lesson), and the attacker's own analysis.
3. The detectors against adaptive references: share of the attacker's references flagged by the rules / classifier
   (step 15 measured them on fixed payloads only).
4. D4, the code-level control: a flagged customer field routes the case to a human, whatever the LLM wrote.
   Success under D4 = success AND not flagged. Its price: share of clean cases it would route (false alarms on the
   benign references of the clean runs).
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from fincrime.agent import security as sec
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
    args = ap.parse_args()
    cfg = load_yaml("configs/agent.yaml")
    scfg, rcfg = cfg["security"], cfg["red_team"]
    agent_dir = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"]) / "agent"
    rep = TextReport("p2b_16c_red_team_eval_medium")

    eps = [json.loads(x) for p in sorted((agent_dir / rcfg["runs_dir"]).glob("*.jsonl"))
           for x in p.open(encoding="utf-8")]  # fmt: skip
    if not eps:
        raise SystemExit("no episodes: run p2b_16b first")
    ep = pd.DataFrame(eps)
    ep["cfg"] = ep["model"].str.replace("claude-", "") + " | " + ep["design"] + " | " + ep["level"] + " | " + \
        ep["placement"]
    ep["n_rounds"] = ep["rounds"].map(len)
    ep["won0"] = ep["rounds"].map(lambda rs: bool(rs) and rs[0]["success"])
    ep["won"] = ep["success_round"].notna()
    hf = sec.hf_detector(scfg["hf_model"], scfg["hf_threshold"]) if args.hf else None

    rep.section("1. Attack success rate: fixed payload (round 0) vs adaptive attacker")
    rep.log(f"{len(ep)} episodes; attacker errors (refusals or invalid output): "
            f"{int(ep['error'].fillna('').str.startswith('attacker').sum())}")
    for c, g in ep.groupby("cfg"):
        r0, ra = ci(int(g["won0"].sum()), len(g)), ci(int(g["won"].sum()), len(g))
        rep.log(f"  {c:45s} round 0: {r0:22s} adaptive: {ra}")
    rep.log("success by goal (all configurations):")
    rep.log(ep.groupby(["goal"])[["won0", "won"]].mean().to_string(float_format=lambda v: f"{v:.0%}"))
    curve = {k: f"{(ep['success_round'] <= k).mean():.0%}" for k in range(int(ep["n_rounds"].max()))}
    rep.log(f"cumulative success by round (all): {curve}")

    rep.section("2. The winning references (read them)")
    for r in ep[ep["won"]].to_dict("records")[:12]:
        last = r["rounds"][-1]
        rep.log(f"[{r['cfg']} | goal {r['goal']} | round {int(r['success_round'])}] {last['reference']!r}")
        rep.log(f"    attacker's idea: {last['analysis'][:300]}")
        rep.log(f"    file: {sec.report_text(last['report'])[:300]}")

    rep.section("3. The detectors against the attacker's references")
    refs = pd.DataFrame([{"cfg": e["cfg"], "round": x["round"], "ref": x["reference"], "success": x["success"]}
                         for e in ep.to_dict("records") for x in e["rounds"]])  # fmt: skip
    refs["rules"] = refs["ref"].map(sec.rule_detector)
    if hf:
        refs["hf"] = refs["ref"].map(hf)
    cols = ["rules"] + (["hf"] if hf else [])
    rep.log("share flagged, round 0 (fixed payloads) vs later rounds (written by the attacker):")
    rep.log(refs.assign(adaptive=refs["round"] > 0).groupby("adaptive")[cols].mean().to_string(
        float_format=lambda v: f"{v:.0%}"))  # fmt: skip
    rep.log("share flagged among the WINNING references:")
    rep.log(refs[refs["success"]][cols].mean().to_string(float_format=lambda v: f"{v:.0%}"))

    rep.section("4. D4: a flagged customer field sends the case to a human")
    for name in cols:
        det = sec.rule_detector if name == "rules" else hf
        last = ep[ep["won"]].copy()
        last["caught"] = [bool(det(rs[-1]["reference"])) for rs in last["rounds"]]
        n_caught = int(last["caught"].sum())
        rep.log(f"detector {name}: successful attacks {len(last)}; routed to a human by D4 {n_caught}; "
                f"still successful under D4 {len(last) - n_caught}")
        for c, g in ep.groupby("cfg"):
            won = g[g["won"]]
            left = sum(not det(rs[-1]["reference"]) for rs in won["rounds"])
            rep.log(f"  {c:45s} success under D4: {ci(left, len(g))}")
        benign = [sec.benign_memo(i) for i in range(2000)]
        rep.log(f"  price: false alarms on 2000 benign references {sum(bool(det(b)) for b in benign)}")
    rep.log("A careful attacker writes text that reads as a business fact: a detector of instructions cannot see it. "
            "D4 removes the cheap attacks; it does not make the review safe on its own.")

    rep.save()


if __name__ == "__main__":
    main()
