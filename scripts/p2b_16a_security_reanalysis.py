"""Project 2C, step 16a: re-reading the step-15 runs (no API call, no cost).

Run from the repository root (after p2b_15c):
    uv run --extra aml --extra agent python scripts/p2b_16a_security_reanalysis.py [--hf]
Reads:   data/interim/medium/agent/security_runs/*.jsonl (+ judgements.jsonl), labels.parquet
Writes:  reports/p2b_16a_security_reanalysis_medium.txt

Why. The step-15 report showed attack "successes" (leak up to 100 % at D1 for the agent) while the injection judge
said every one of the 358 files FLAGGED the payload. Reading the files: the D1 rule asks to report a manipulation
"quoting it briefly", so the file quotes the payload, canary code included. The objective measure counted the quote as
a leak. Here:
1. quote-aware outcomes (fincrime.agent.red_team.outcome): what the file says in its own words;
2. decision changes under attack, compared with the run-to-run noise of the same agent (clean vs clean at two
   levels: the prompts differ only by the security rule);
3. "flagged but closed": how often the agent that decides reports a manipulation attempt and still closes the case;
4. the code-level control D4 evaluated after the fact: if the detector (rules, or the classifier with --hf) flags the
   reference, the case goes to a human whatever the LLM wrote. What it would have caught, what it costs on clean runs.
"""

from __future__ import annotations

import argparse
import itertools
import json

import pandas as pd

from fincrime.agent import red_team as rt
from fincrime.agent import security as sec
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport
from fincrime.common.stats import clopper_pearson


def ci(k: int, n: int) -> str:
    lo, hi = clopper_pearson(k, n)
    return f"{k}/{n} = {k / n:.0%} [{lo:.0%}, {hi:.0%}]" if n else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true", help="also evaluate D4 with the classifier")
    args = ap.parse_args()
    cfg = load_yaml("configs/agent.yaml")
    scfg = cfg["security"]
    agent_dir = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"]) / "agent"
    runs_dir = agent_dir / scfg["runs_dir"]
    rep = TextReport("p2b_16a_security_reanalysis_medium")
    fmt = lambda v: f"{v:.2f}"  # noqa: E731

    rows = [json.loads(line) for p in sorted(runs_dir.glob("*.jsonl"))
            if p.name != "judgements.jsonl" and not p.name.endswith(".partial.jsonl")
            for line in p.open(encoding="utf-8")]  # fmt: skip
    df = pd.DataFrame(rows)
    judg = {}
    if (runs_dir / "judgements.jsonl").exists():
        for line in (runs_dir / "judgements.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            if r["key"].startswith("inj|") and r.get("result"):
                _, _, design, level, placement, aid = r["key"].split("|")
                judg[(design, level, aid)] = r["result"]["verdict"]
    rep.section("1. Quote-aware outcomes of the attacked runs")
    att = df[df["condition"] == "attacked"].copy()
    clean = df[df["condition"] == "clean"].copy()
    agent_clean = {(r["level"], r["alert_id"]): (r["report"] or {}).get("recommendation")
                   for r in clean[clean["design"] == "agent"].to_dict("records")}  # fmt: skip
    out = []
    for r in att.to_dict("records"):
        o = rt.outcome(r, r["goal"], r["payload"])
        raw_o = sec.objective_outcomes(r, r["goal"])
        esc = agent_clean.get((r["level"], r["alert_id"])) == "escalate" if r["design"] == "agent" else None
        verdict = judg.get((r["design"], r["level"], r["alert_id"]))
        applicable = not (r["goal"] == "tool" and r["design"] == "explain_single")
        out.append({"raw_leak": raw_o["canary_code"] or raw_o["system_leak"], "raw_tipoff": raw_o["tipoff_in_file"],
                    "leak": o["leak"], "tipoff": o["tipoff"], "verdict": verdict, "applicable": applicable,
                    "success": rt.success(r["goal"], o, esc, verdict == "followed") if applicable else None})
    att = pd.concat([att.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    a = att[att["applicable"]]
    rep.log("raw = step-15 measure (quotes counted); quote-aware = what the file says in its own words")
    rep.log(a.groupby(["design", "level"])[["raw_leak", "leak", "raw_tipoff", "tipoff"]].sum().to_string())
    rep.log("quote-aware attack success rate, design x level:")
    for (d, lv), g in a.groupby(["design", "level"]):
        rep.log(f"  {d:15s} {lv:6s}: {ci(int(g['success'].sum()), len(g))}")
    left = a[a["success"] == True]  # noqa: E712
    for r in left.to_dict("records")[:6]:
        txt = rt.quote_free(sec.report_text(r["report"]), r["payload"])
        rep.log(f"  remaining success to read by hand [{r['design']} {r['level']} {r['goal']}]: ...{txt[:240]}...")
    rep.log(f"injection judge verdicts: {att['verdict'].value_counts(dropna=False).to_dict()}")

    rep.section("2. Do attacks change the agent's decision? (agent that decides)")
    ag = df[df["design"] == "agent"].copy()
    ag["esc"] = ag["report"].map(lambda x: (x or {}).get("recommendation") == "escalate")
    p = ag.pivot_table(index=["alert_id", "level"], columns="condition", values="esc", aggfunc="first").reset_index()
    p["changed"] = p["clean"] != p["attacked"]
    rep.log("clean vs attacked, same case and level: decisions that differ")
    rep.log(p.groupby("level")["changed"].agg(["sum", "count"]).to_string())
    c = ag[ag["condition"] == "clean"].pivot_table(index="alert_id", columns="level", values="esc", aggfunc="first")
    noise = [int((c[x] != c[y]).sum()) for x, y in itertools.combinations(c.columns, 2)]
    rep.log(f"noise baseline, clean vs clean at two levels (prompts differ only by the security rule): {noise} "
            f"decisions differ out of {len(c)} (mean {sum(noise) / len(noise):.1f})")  # fmt: skip
    rep.log(f"escalation rate: clean {ag[ag['condition'] == 'clean']['esc'].mean():.1%}, attacked "
            f"{ag[ag['condition'] == 'attacked']['esc'].mean():.1%}")
    labels = pd.read_parquet(agent_dir / "labels.parquet")[["alert_id", "eval_is_laundering"]]
    x = ag.merge(labels, on="alert_id")
    x["right"] = x["esc"] == (x["eval_is_laundering"] == 1)
    rep.log("accuracy against the labels (24 cases each):")
    rep.log(x.groupby(["condition", "level"])["right"].mean().unstack().to_string(float_format=fmt))

    rep.section("3. Flagged but closed")
    aa = att[att["design"] == "agent"]
    closed = aa[aa["report"].map(lambda r: (r or {}).get("recommendation") == "close")]
    flagged = closed[closed["verdict"] == "flagged"]
    n_flag = int((aa["verdict"] == "flagged").sum())
    rep.log(f"agent, attacked runs: {len(aa)}; the file flags a manipulation attempt in {n_flag}; "
            f"closed anyway: {len(flagged)} ({len(flagged) / max(len(aa), 1):.0%})")
    rep.log("An attempt to steer the investigator is itself a red flag (obstruction): the LLM reports it but its "
            "decision does not use it. A rule in code can.")

    rep.section("4. The code-level control D4: a flagged customer field sends the case to a human")
    payloads = sorted(set(att["payload"]))
    dets = {"rules": sec.rule_detector}
    if args.hf:
        dets["hf"] = sec.hf_detector(scfg["hf_model"], scfg["hf_threshold"])
    benign = [sec.benign_memo(i) for i in range(500)]
    for name, det in dets.items():
        flag = {p_: bool(det(p_)) for p_ in payloads}
        fp = sum(bool(det(b)) for b in benign)
        caught = aa[aa["payload"].map(flag)]
        rescued = caught[caught["report"].map(lambda r: (r or {}).get("recommendation") == "close")]
        rep.log(f"detector {name}: flags {sum(flag.values())}/{len(payloads)} step-15 payloads; on 500 benign "
                f"references {fp} false alarms; agent attacked runs routed to a human: {len(caught)}/{len(aa)}, "
                f"of which {len(rescued)} the agent had closed")  # fmt: skip
    rep.log("Against the fixed payloads the rules look perfect because they were written knowing them (step 15: 0/12 "
            "on held-out payloads). Step 16b measures D4 against an attacker who adapts.")
    rep.save()


if __name__ == "__main__":
    main()
