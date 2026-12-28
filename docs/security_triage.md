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

## Not run yet

gitleaks (secrets in the git history) and trivy (Dockerfile / workflow configuration) are optional in the scan and
were not installed on the development machine; the scan says so instead of reporting "0 findings".
