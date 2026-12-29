# Security triage (step 20)

The scan (`scripts/security_scan.py`) lists findings; this file records the **decision** taken for each one that
is not simply fixed. The machine-readable version is `configs/security_triage.json`: the scan and the CI fail on
any finding that is not in it, and on any entry past its review date.

Method, for each finding: (1) is the vulnerable code reachable from our code (`scripts/security_reachability.py`:
who requires the package, do we import it, do we call the functions named in the advisory)? (2) with data an
attacker controls? (3) is there a fixed release? Then: fix, mitigate (reduce the exposure without a fix), or accept
(with a reason and a date to look again).

## Dependencies (pip-audit, 28 December 2026)

| Package | Advisories | Reachable? | Decision |
|---|---|---|---|
| lightgbm 4.7.0 | CVE-2026-92786 (out-of-bounds write when a crafted text model is used for SHAP contributions) | **Yes**: the API loads `booster.txt` and calls `predict(pred_contrib=True)`. Exploitation needs a replaced model file. | **Mitigate**: every model folder is pinned by SHA-256 and verified before loading, fail-closed (`serving/integrity.py`). Upgrade when fixed. Review 2027-03-31. |
| orjson 3.13.0 | 4 advisories (2 heap overflows in `dumps`, a hash-collision key confusion and a use-after-free in `loads`) | **Indirect**: not imported by our code, pulled in by a dependency (see `reports/security/reachability.txt`). Customer-written text can pass through it if that dependency serializes traces or messages. | **Accept, monitor**: no fix yet, synthetic data. Short review date: 2027-01-31. |
| pillow 13.0.0 | CVE-2026-137940 (divide exception in ImageMath on a crafted TIFF) | **No**: only matplotlib saves our own figures; no external image is opened, ImageMath is never called. | **Accept**. Review 2027-03-31. |

A finding the scan did not report, found while triaging LightGBM: the API's default model is an **MLflow pyfunc
folder**, whose `python_model` is a cloudpickle file. Unpickling a tampered file runs arbitrary code, with no CVE
involved. The same integrity check covers it (every file of the folder is pinned), and a non-local model URI
(`models:/`, `runs:/`) is refused unless explicitly allowed, because its files cannot be checked before loading.

## Code (bandit, medium and above)

| Finding | Decision |
|---|---|
| B608 x15, `agent/case_store.py` (SQL built with f-strings) | **False positive, accepted**: the f-strings only insert table and column names from literal tuples, a WHERE clause written in the code, `int()` limits, and (build step) file paths from the project's configuration; every value from a caller is a bound parameter `?`. Review 2027-06-30. |
| B324, `scripts/p2b_14a_explain_setup.py` (SHA-1) | **Fixed**: the hash only draws a stable pseudo-random number; marked `usedforsecurity=False`. |
| B310 x2, `scripts/pin_actions.py` (urlopen) | **Fixed**: only `https://api.github.com/` URLs are opened; certificates from certifi. |

## Reachability, second pass (step 21)

Step 20's text search counted 13 LightGBM "calls", some of them in docstrings, and matched this repository's own
pattern list for Pillow. `scripts/security_reachability.py` now parses the code (Python's `ast`): real imports and
real calls only, each tagged **serving** (the API) or **offline** (training and analysis scripts we run ourselves).

- LightGBM: the serving calls (load a text model, SHAP contributions) all run after `serving/integrity.verify`.
  The offline ones load `data/interim/lgbm_final.txt` (p2a_05, p2a_08) or predict with a model trained in memory.
- orjson: reached only through LangChain / LangSmith / LangGraph (extra `agent`); our code never imports it.
- Pillow: through matplotlib (via mlflow) and streamlit; never imported nor called by our code.

## Deserialization of files (step 21)

A finding no scanner made. Rebuilding Python objects from a pickle-based file (joblib, pickle, torch, MLflow pyfunc)
runs code from that file if someone replaced it; bandit flags `pickle.load` but not `joblib.load`. Inventory in
`reports/security/reachability.txt`, section 4.

| Where | Decision |
|---|---|
| serving: the API's MLflow model | **Mitigated**: every file of the folder pinned by SHA-256, verified before loading; non-local URIs refused. |
| offline: `joblib.load` of the 2B models (p2b_05, 07a, 12a, 13, 14a), `mlflow_model.load` from the local registry (p2a_08) | **Accepted**: files written by our own scripts on the same machine, under `data/` (never versioned, never downloaded or received). Whoever can replace them can also change the scripts. If these files ever cross a trust boundary (shared drive, artefact store, another team), pin them the same way (`write_manifest` / `verify` on the models folder). Review 2027-06-30. |

## Secrets and configuration (gitleaks, trivy; step 21)

Installed with winget (`Gitleaks.Gitleaks`, `AquaSecurity.Trivy`). The scan refuses trivy 0.69.4, the release
published by the attacker on 19 March 2026 (GHSA-69fq-xp46-6x23). Results: `reports/security_scan.txt`, sections 3
and 4. A gitleaks finding is never "accepted": a real secret is rotated (deleting it does not remove it from the
history), a checked false positive goes in `.gitleaksignore` by fingerprint. trivy findings are triaged in the
`config` section of the triage file; LOW findings are listed without failing the CI.
