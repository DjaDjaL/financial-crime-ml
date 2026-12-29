"""Project 2C, steps 19c-20: scanning the repository itself, then comparing the findings with the triage file.

Run from the repository root (no API key; the tools download their vulnerability databases themselves):
    uv run --no-project python scripts/security_scan.py          # report
    uv run --no-project python scripts/security_scan.py --ci     # same, exit code 1 on anything untriaged
Writes:  reports/security_scan.txt, reports/security/ (raw outputs: pip-audit JSON, SBOM, bandit JSON, gitleaks JSON,
         trivy JSON). reports/security/ holds no secret: gitleaks runs with --redact.
Reads:   configs/security_triage.json (step 20: accepted findings, each with a reason, a decision and a review date)

1. Dependencies: the locked environment exported by uv (exact versions + hashes), audited by pip-audit against known
   vulnerabilities (PyPI advisory database / OSV), and the same list as a CycloneDX SBOM (software bill of
   materials: the inventory of what the project ships).
2. Code: bandit (static analysis for common Python security mistakes), medium severity and above.
3. Secrets: gitleaks over the git history (a key committed once stays in the history even after deletion). Skipped
   if gitleaks is not installed.
4. Container and configuration: trivy config on the Dockerfile and workflow. Skipped if trivy is not installed.
   Note: trivy itself was the target of a supply-chain attack in March 2026: install a release published after the
   fix, from the official page, and check its checksum.
   Step 21: trivy findings are parsed (JSON) and triaged like the others (section "config" of the triage file,
   by target + check id); LOW findings are listed but do not fail --ci. gitleaks findings always fail --ci: a
   real secret must be rotated (removing it from the code does not remove it from the history), a checked false
   positive goes in .gitleaksignore (its fingerprint), which gitleaks reads by itself.
5. Triage (step 20): every finding is NEW (fails --ci), ACCEPTED (in the triage file, review date not passed) or
   EXPIRED (in the triage file, review date passed: fails --ci). A scan that only lists findings is not a process:
   someone has to decide, write down why, and look again.
pip-audit and bandit run through uvx (each in its own throwaway environment). This script uses the standard library
only, so the CI can run it without installing the project.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=900)  # noqa: S603 - fixed tool names, no shell  # nosec B603  # fmt: skip
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError:
        return -1, f"not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return -2, "timeout"


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def section(self, title: str) -> None:
        self.log(f"\n=== {title} " + "=" * max(3, 74 - len(title)))

    def log(self, text: str) -> None:
        print(text)
        self.lines.append(text)

    def save(self) -> None:
        path = ROOT / "reports" / "security_scan.txt"
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"\n-> report written to {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ci", action="store_true", help="exit code 1 if a finding is new or past its review date")
    args = ap.parse_args()
    out = ROOT / "reports" / "security"
    out.mkdir(parents=True, exist_ok=True)
    triage = json.loads((ROOT / "configs" / "security_triage.json").read_text(encoding="utf-8"))
    today = dt.date.today()
    rep = Report()
    problems: list[str] = []

    rep.section("1. Dependencies (uv export -> pip-audit, CycloneDX SBOM)")
    req = out / "requirements_locked.txt"
    code, log = run(["uv", "export", "--all-extras", "--format", "requirements-txt", "--no-emit-project", "-o",
                     str(req)])  # fmt: skip
    vulns: dict[str, dict] = {}  # one entry per advisory id (pip-audit can list the same id twice)
    if code != 0:
        rep.log(f"uv export failed: {log[-500:]}")
        problems.append("uv export failed")
    else:
        n_pkg = sum(1 for x in req.read_text(encoding="utf-8").splitlines() if "==" in x)
        rep.log(f"uv export: {n_pkg} pinned packages")
        code, log = run(["uvx", "pip-audit", "--require-hashes", "--disable-pip", "-r", str(req), "-f", "json", "-o",
                         str(out / "pip_audit.json")])  # fmt: skip
        try:
            data = json.loads((out / "pip_audit.json").read_text(encoding="utf-8"))
            for d in data.get("dependencies", []):
                for v in d.get("vulns", []):
                    vulns.setdefault(v["id"], {"package": d["name"], "version": d["version"], "id": v["id"],
                                               "aliases": v.get("aliases", []),
                                               "fix": ",".join(v.get("fix_versions", []))})  # fmt: skip
            rep.log(f"pip-audit: {len(data.get('dependencies', []))} packages audited, {len(vulns)} distinct "
                    f"advisories")  # fmt: skip
        except (OSError, json.JSONDecodeError):
            rep.log(f"pip-audit did not produce a report (exit {code}): {log[-800:]}")
            problems.append("pip-audit failed")
        run(["uvx", "pip-audit", "--require-hashes", "--disable-pip", "-r", str(req), "-f", "cyclonedx-json", "-o",
             str(out / "sbom.cdx.json")])  # fmt: skip
        if (out / "sbom.cdx.json").exists():
            sbom = json.loads((out / "sbom.cdx.json").read_text(encoding="utf-8"))
            rep.log(f"SBOM (CycloneDX): {len(sbom.get('components', []))} components -> reports/security/sbom.cdx.json")

    rep.section("2. Code (bandit, medium severity and above)")
    code, log = run(["uvx", "bandit", "-r", "src", "scripts", "-ll", "-f", "json", "-o", str(out / "bandit.json")])
    findings: list[dict] = []
    try:
        b = json.loads((out / "bandit.json").read_text(encoding="utf-8"))
        findings = [{"file": r["filename"].replace("\\", "/").lstrip("./"), "line": r["line_number"],
                     "test_id": r["test_id"], "severity": r["issue_severity"], "text": r["issue_text"]}
                    for r in b.get("results", [])]  # fmt: skip
        rep.log(f"bandit: {len(findings)} findings (medium+)")
    except (OSError, json.JSONDecodeError):
        rep.log(f"bandit did not produce a report (exit {code}): {log[-800:]}")
        problems.append("bandit failed")

    rep.section("3. Secrets in the git history (gitleaks)")
    if shutil.which("gitleaks"):
        rep.log(run(["gitleaks", "version"])[1].strip()[:60] or "gitleaks version unknown")
        args_g = ["gitleaks", "git", "--redact", "--report-format", "json", "--report-path",
                  str(out / "gitleaks.json"), "."]  # fmt: skip
        code, log = run(args_g)
        if "unknown command" in log:  # gitleaks before v8.19 has `detect` instead of `git`
            code, log = run(["gitleaks", "detect", "--redact", "--report-format", "json", "--report-path",
                             str(out / "gitleaks.json"), "--source", "."])  # fmt: skip
        try:
            leaks = json.loads((out / "gitleaks.json").read_text(encoding="utf-8")) or []
            rep.log(f"gitleaks: {len(leaks)} potential secret(s) (values redacted; findings whose fingerprint is in "
                    f".gitleaksignore are already left out by gitleaks)")  # fmt: skip
            for x in leaks[:20]:
                rep.log(f"  NEW {x.get('File')}:{x.get('StartLine')} rule {x.get('RuleID')} "
                        f"fingerprint {x.get('Fingerprint')}")  # fmt: skip
            if leaks:
                problems.append(f"{len(leaks)} potential secret(s): rotate the real ones; add checked false positives "
                                f"to .gitleaksignore")  # fmt: skip
        except (OSError, json.JSONDecodeError):
            rep.log(f"gitleaks exit {code}: {log[-500:]}")
            problems.append("gitleaks failed")
    else:
        rep.log("gitleaks not installed: skipped")

    rep.section("4. Container and CI configuration (trivy config)")
    misconfigs: list[dict] = []
    if shutil.which("trivy"):
        version = run(["trivy", "--version"])[1].strip().splitlines()
        rep.log(version[0] if version else "trivy version unknown")
        if version and "0.69.4" in version[0]:  # the malicious release of 19 March 2026 (GHSA-69fq-xp46-6x23)
            problems.append("trivy 0.69.4 is the compromised release: uninstall it and rotate credentials")
        code, log = run(["trivy", "config", "--format", "json", "--output", str(out / "trivy_config.json"), "."])
        try:
            data = json.loads((out / "trivy_config.json").read_text(encoding="utf-8"))
            for r in data.get("Results") or []:
                for m in r.get("Misconfigurations") or []:
                    if m.get("Status", "FAIL") == "FAIL":
                        misconfigs.append({"target": r.get("Target", "").replace("\\", "/"), "id": m.get("ID", ""),
                                           "avd": m.get("AVDID", ""), "severity": m.get("Severity", ""),
                                           "title": m.get("Title", "")})  # fmt: skip
            rep.log(f"trivy config: {len(misconfigs)} failed check(s)")
        except (OSError, json.JSONDecodeError):
            rep.log(f"trivy exit {code}: {log[-500:]}")
            problems.append("trivy failed")
    else:
        rep.log("trivy not installed: skipped")

    rep.section("5. Triage (configs/security_triage.json)")
    accepted_ids = {i: t for t in triage["dependencies"] for i in t["ids"]}
    for v in sorted(vulns.values(), key=lambda x: (x["package"], x["id"])):
        t = next((accepted_ids[i] for i in [v["id"], *v["aliases"]] if i in accepted_ids), None)
        if t is None:
            status = "NEW"
            problems.append(f"untriaged {v['package']} {v['id']}")
        elif dt.date.fromisoformat(t["review_by"]) < today:
            status = "EXPIRED"
            problems.append(f"review date passed for {v['package']} {v['id']}")
        else:
            status = f"ACCEPTED ({t['decision']}, review by {t['review_by']})"
        rep.log(f"  {v['package']} {v['version']} {v['id']}: {status}; fixed in: {v['fix'] or 'no fix yet'}")
    code_triage = triage["code"]
    by_rule: dict[tuple[str, str], int] = {}
    for f in findings:
        t = next((c for c in code_triage if c["file"] == f["file"] and c["test_id"] == f["test_id"]), None)
        if t is None:
            problems.append(f"untriaged {f['test_id']} {f['file']}:{f['line']}")
            rep.log(f"  NEW {f['file']}:{f['line']} {f['test_id']} {f['severity']}: {f['text'][:110]}")
        elif dt.date.fromisoformat(t["review_by"]) < today:
            problems.append(f"review date passed for {f['test_id']} {f['file']}")
            rep.log(f"  EXPIRED {f['file']}:{f['line']} {f['test_id']}")
        else:
            by_rule[(f["file"], f["test_id"])] = by_rule.get((f["file"], f["test_id"]), 0) + 1
    for (file, test_id), k in by_rule.items():
        rep.log(f"  {file} {test_id}: {k} findings ACCEPTED (false positive, see the triage file)")
    for m in misconfigs:  # step 21: configuration findings, triaged by target + check id
        t = next((c for c in triage.get("config", []) if c["target"] == m["target"] and c["id"] in (m["id"], m["avd"])),
                 None)  # fmt: skip
        label = f"{m['target']} {m['id']} {m['severity']}: {m['title'][:90]}"
        if t is None and m["severity"] in ("MEDIUM", "HIGH", "CRITICAL"):
            problems.append(f"untriaged {m['id']} {m['target']}")
            rep.log(f"  NEW {label}")
        elif t is None:
            rep.log(f"  LOW, not gated: {label}")
        elif dt.date.fromisoformat(t["review_by"]) < today:
            problems.append(f"review date passed for {m['id']} {m['target']}")
            rep.log(f"  EXPIRED {label}")
        else:
            rep.log(f"  ACCEPTED ({t['decision']}, review by {t['review_by']}) {label}")
    rep.log(f"summary: {len(problems)} problem(s)" + (": " + "; ".join(problems[:10]) if problems else ""))
    rep.save()
    if args.ci and problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
