"""Project 2B, step 11 on HI-Medium: maker-checker, an investigator agent and a reviewer agent (LangGraph).

Run from the repository root, AFTER the maker-checker runs of p2b_07b (see the step-11 commands):
    uv run --extra aml --extra agent python scripts/p2b_11_multi_agent.py
Reads:   data/interim/medium/agent/runs/{dev,test2}_<model>_agent_v2_mc.jsonl and the single-agent runs
         (v2, v2_rerun) of the same cases, labels.parquet, alerts_valid.parquet, alerts_test.parquet
Writes:  reports/p2b_11_multi_agent_medium.txt, reports/figures/p2b_11_maker_checker.mmd

Sections:
 1. The graph, drawn by LangGraph (Mermaid).
 2. What the reviewer did: outcomes (accepted at once, accepted after revision, disagreement), objections per case,
    how often a challenge changed the investigator's decision, and whether those changes were right.
 3. Decisions: single agent (v2) vs maker-checker on the same cases, with the run-to-run noise (v2 vs v2_rerun)
    as reference, accuracy at the balanced and at the real mix, paired McNemar, and LightGBM.
 4. Policies built from the two agents: maker's final report; reviewer's own decision; escalate if either says so;
    disagreements sent to a human (the human assumed right: an upper bound) with the share of cases sent.
 5. Cost and effort: tokens, model calls, tool calls, seconds, USD per case, single vs maker-checker.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from fincrime.agent.evaluate import cost_usd
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

REAL_SHARE = 0.591


def mcnemar(right_a: np.ndarray, right_b: np.ndarray) -> tuple[int, int, float]:
    b, c = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def real_mix(y: np.ndarray, pred: np.ndarray) -> float:
    return REAL_SHARE * pred[y == 1].mean() + (1 - REAL_SHARE) * (1 - pred[y == 0].mean())


def load(path, prices) -> pd.DataFrame:
    rows = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        rp, rv = r.get("report") or {}, r.get("review") or {}
        reports, reviews = rv.get("reports", []), rv.get("reviews", [])
        rows.append({"alert_id": r["alert_id"], "ok": r["status"] == "ok",
                     "escalate": int(rp.get("recommendation") == "escalate"), "confidence": rp.get("confidence"),
                     "first_escalate": int(reports[0]["recommendation"] == "escalate") if reports else np.nan,
                     "n_reports": len(reports), "n_reviews": len(reviews), "outcome": rv.get("outcome", "single"),
                     "objections": sum(len(v["objections"]) for v in reviews),
                     "reviewer_escalate": int(reviews[-1]["recommended_decision"] == "escalate") if reviews else np.nan,
                     "reviewer_first_escalate": int(reviews[0]["recommended_decision"] == "escalate") if reviews else np.nan,  # noqa: E501
                     "first_verdict": reviews[0]["verdict"] if reviews else None,
                     "reviewer_confidence": reviews[-1]["confidence"] if reviews else np.nan,
                     "first_objections": reviews[0]["objections"] if reviews else [],
                     "usd": cost_usd(r.get("usage", {}), prices), "llm_calls": r.get("llm_calls", 0),
                     "reviewer_calls": rv.get("reviewer_calls", 0), "tool_calls": len(r.get("tool_calls") or []),
                     "input_tokens": r.get("usage", {}).get("input_tokens", 0), "seconds": r.get("seconds", 0.0)})  # fmt: skip  # noqa: E501
    return pd.DataFrame(rows)


def main() -> None:
    rep = TextReport("p2b_11_multi_agent_medium")
    t0 = time.time()
    cfg = load_yaml("configs/agent.yaml")
    prices = cfg["budget"]["prices_usd_per_mtok"]
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    labels = pd.read_parquet(agent_dir / "labels.parquet")[["alert_id", "eval_is_laundering"]]
    probs = []
    for f, prefix in (("alerts_valid.parquet", "V-"), ("alerts_test.parquet", "T-")):
        a = pd.read_parquet(interim / f, columns=["tx_id", "probability"])
        probs.append(pd.DataFrame({"alert_id": prefix + a["tx_id"].astype(str), "probability": a["probability"]}))
    prob = pd.concat(probs, ignore_index=True)
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    pd.set_option("display.width", 250)

    rep.section("1. The maker-checker graph (Mermaid)")
    try:
        from fincrime.agent.harness import RunResult
        from fincrime.agent.llm import ScriptedLLM
        from fincrime.agent.multi_agent import build_maker_checker
        from fincrime.agent.tools import ToolBox
        from fincrime.agent.tracing import NoTracer

        class _Store:  # a stub store: drawing the graph needs no data
            def alert(self, alert_id):
                return {"alert_id": alert_id, "tx_id": 0, "timestamp": pd.Timestamp("2022-09-10"), "from_key": "1|A",
                        "to_key": "2|B", "from_entity_type": "Corporation", "to_entity_type": "Individual",
                        "amount_usd": 1.0, "amount_paid": 1.0, "payment_currency": "US Dollar", "amount_received": 1.0,
                        "receiving_currency": "US Dollar", "payment_format": "ACH", "reasons": "[]",
                        "probability": 0.5, "score_final": 0.5}  # fmt: skip

        res = RunResult("draw", "draw", "agent")
        graph, *_ = build_maker_checker(ScriptedLLM([]), "draw", ToolBox(_Store(), "draw"), {**cfg["agent"],
                                        "prompt_version": "v2"}, res, NoTracer())  # fmt: skip
        mmd = graph.get_graph().draw_mermaid()
        out = repo_path("reports/figures/p2b_11_maker_checker.mmd")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(mmd, encoding="utf-8")
        rep.log(mmd)
    except Exception as e:  # noqa: BLE001 - the drawing is a convenience
        rep.log(f"graph not drawn: {type(e).__name__}: {e}")

    for split in ("dev", "test2"):
        mc_files = sorted((agent_dir / "runs").glob(f"{split}_*_agent_v2_mc.jsonl"))
        if not mc_files:
            rep.section(f"{split}: no maker-checker run yet")
            continue
        for mc_path in mc_files:
            model = mc_path.stem.split("_")[1]
            mp = prices.get(model, {"input": 0, "output": 0})
            mc = load(mc_path, mp).merge(labels, on="alert_id").merge(prob, on="alert_id")
            mc = mc[mc["ok"]]
            single = {}
            for tag in ("v2", "v2_rerun"):
                p = agent_dir / "runs" / f"{split}_{model}_agent_{tag}.jsonl"
                if p.exists():
                    single[tag] = load(p, mp).merge(labels, on="alert_id")
                    single[tag] = single[tag][single[tag]["ok"]].set_index("alert_id")
            y = mc["eval_is_laundering"].to_numpy()

            # ------------------------------------------------------------------------------------ 2. reviewer
            rep.section(f"2. {split} / {model}: what the reviewer did ({len(mc)} cases)")
            first = mc["n_reviews"].gt(0)
            mc["path"] = np.select([mc["outcome"].eq("accepted") & mc["n_reports"].eq(1),
                                    mc["outcome"].eq("accepted"), mc["outcome"].eq("disagreement")],
                                   ["accepted at once", "accepted after revision", "disagreement"], "other")  # fmt: skip  # noqa: E501
            rep.log(mc["path"].value_counts().to_string())
            changed = first & (mc["first_escalate"] != mc["escalate"])
            right_now, right_before = mc["escalate"] == y, mc["first_escalate"] == y
            rep.log(f"objections per case: mean {mc['objections'].mean():.2f}; the investigator changed its decision "
                    f"after a challenge on {int(changed.sum())} cases: {int((changed & right_now).sum())} changes "
                    f"made it right, {int((changed & right_before).sum())} made it wrong")  # fmt: skip
            rep.log("three example objections (first review):")
            for o in [x for lst in mc["first_objections"] for x in lst][:3]:
                rep.log(f"  - {o[:240]}")

            # ------------------------------------------------------------------------------------ 3. decisions
            rep.section(f"3. {split} / {model}: decisions, single agent vs maker-checker (same cases)")
            rows, idx = [], mc.set_index("alert_id")
            p_lgb = (mc["probability"].to_numpy() >= 0.5).astype(int)
            entries = [("LightGBM >= 0.5", p_lgb), ("maker-checker: first report (no review)",
                                                     mc["first_escalate"].to_numpy().astype(int)),
                       ("maker-checker: final report", mc["escalate"].to_numpy())]  # fmt: skip
            for tag, s in single.items():
                entries.append((f"single agent {tag}", s.reindex(idx.index)["escalate"].to_numpy()))
            for name, pred in entries:
                ok = ~pd.isna(pred)
                pr, yy = pred[ok].astype(int), y[ok]
                b, c, p = mcnemar(pr == yy, mc["escalate"].to_numpy()[ok] == yy)
                rows.append({"decision": name, "n": int(ok.sum()), "accuracy": (pr == yy).mean(),
                             "recall": pr[yy == 1].mean(), "specificity": 1 - pr[yy == 0].mean(),
                             "real_mix_acc": real_mix(yy, pr), "right_only_this": b, "right_only_mc_final": c,
                             "mcnemar_p_vs_mc_final": p})  # fmt: skip
            rep.log(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
            if {"v2", "v2_rerun"} <= single.keys():
                a, b2 = single["v2"].reindex(idx.index)["escalate"], single["v2_rerun"].reindex(idx.index)["escalate"]
                rep.log(f"noise floor: v2 vs v2_rerun change {int((a != b2).sum())} verdicts; maker-checker final "
                        f"vs v2 change {int((idx['escalate'] != a).sum())}")  # fmt: skip
            conf = mc["confidence"].astype(float).to_numpy()
            rep.log(f"confidence of the final report: corr with LightGBM probability "
                    f"{np.corrcoef(conf, mc['probability'])[0, 1]:.2f}; Brier {np.mean((conf - y) ** 2):.3f}")  # fmt: skip  # noqa: E501
            if "v2" in single:
                c2 = single["v2"].reindex(idx.index)["confidence"].astype(float).to_numpy()
                rep.log(f"single agent v2 on the same cases: corr {np.corrcoef(c2, mc['probability'])[0, 1]:.2f}; "
                        f"Brier {np.mean((c2 - y) ** 2):.3f} (anchoring on the score and calibration, before / after)")  # fmt: skip  # noqa: E501

            # ------------------------------------------------------------------------------------ 4. policies
            rep.section(f"4. {split} / {model}: decision policies built from the two agents")
            # the reviewer's INDEPENDENT decision is the one of its first review, before any revision by the maker
            rev_dec = mc["reviewer_first_escalate"].fillna(mc["first_escalate"]).to_numpy().astype(int)
            first_dec = mc["first_escalate"].to_numpy().astype(int)
            silent = (mc["first_verdict"] == "accept") & (mc["reviewer_first_escalate"] != mc["first_escalate"])
            rep.log(f"first review: reviewer's own decision differs from the first report on "
                    f"{int((rev_dec != first_dec).sum())} cases, of which {int(silent.sum())} were nonetheless "
                    f"ACCEPTED (silent disagreement); accuracy of the reviewer's independent decision "
                    f"{(rev_dec == y).mean():.3f} vs first report {(first_dec == y).mean():.3f}")  # fmt: skip
            either = np.maximum(mc["escalate"].to_numpy(), rev_dec)
            disagree = (first_dec != rev_dec) | mc["outcome"].eq("disagreement").to_numpy()
            human = np.where(disagree, y, mc["escalate"].to_numpy())
            rows = []
            for name, pred, share in (("maker's final report", mc["escalate"].to_numpy(), 0.0),
                                      ("reviewer's independent decision (first review)", rev_dec, 0.0),
                                      ("escalate if either agent says so", either, 0.0),
                                      ("disagreement -> human (assumed right)", human, disagree.mean())):  # fmt: skip
                rows.append({"policy": name, "accuracy": (pred == y).mean(), "recall": pred[y == 1].mean(),
                             "specificity": 1 - pred[y == 0].mean(), "real_mix_acc": real_mix(y, pred),
                             "share_to_human": share})  # fmt: skip
            rep.log(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
            rep.log("the human line is an upper bound (a human is not always right: see the step-8 demo); its value is "
                    "the share of cases sent: the agents' disagreement as a routing signal")  # fmt: skip

            # ------------------------------------------------------------------------------------ 5. cost
            rep.section(f"5. {split} / {model}: cost and effort per case")
            rows = [{"engine": "maker-checker", "usd": mc["usd"].mean(), "model_calls": mc["llm_calls"].mean()
                     + mc["reviewer_calls"].mean(), "tool_calls": mc["tool_calls"].mean(),
                     "input_tokens": mc["input_tokens"].mean(), "seconds": mc["seconds"].mean()}]  # fmt: skip
            if "v2" in single:
                s = single["v2"].reindex(idx.index)
                rows.append({"engine": "single agent v2", "usd": s["usd"].mean(), "model_calls": s["llm_calls"].mean(),
                             "tool_calls": s["tool_calls"].mean(), "input_tokens": s["input_tokens"].mean(),
                             "seconds": s["seconds"].mean()})  # fmt: skip
            rep.log(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
