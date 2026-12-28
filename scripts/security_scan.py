"""Project 2C, step 19c: scanning the repository itself (dependencies, code, secrets, container).

Run from the repository root (no API key needed; nothing is sent anywhere except the vulnerability databases'
downloads made by the tools themselves):
    uv run python scripts/security_scan.py
Writes:  reports/security_scan.txt, reports/security/ (raw outputs: pip-audit JSON, SBOM, bandit JSON, gitleaks JSON,
         trivy text). reports/security/ holds no secret: gitleaks runs with --redact.

1. Dependencies: the locked environment exported by uv (exact versions + hashes), audited by pip-audit against known
   vulnerabilities (PyPI advisory database / OSV), and the same list as a CycloneDX SBOM (software bill of
   materials: the inventory of what the project ships).
2. Code: bandit (static analysis for common Python security mistakes: shell injection, unsafe deserialisation,
   hard-coded passwords, ...), medium severity and above.
3. Secrets: gitleaks over the git history (an API key committed once stays in the history even after deletion).
   Skipped if gitleaks is not installed.
4. Container and configuration: trivy config on the Dockerfile and workflow (runs as root? unpinned images?).
   Skipped if trivy is not installed. Note: trivy itself was the target of a supply-chain attack in March 2026
   (malicious v0.69.4 binary, force-pushed trivy-action tags): install a release published after the fix, from the
   official page, and check its checksum.
pip-audit and bandit run through uvx (each in its own throwaway environment, not in the project's).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from fincrime.common.config import repo_path
from fincrime.common.report import TextReport


def run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=900)  # fmt: skip
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError:
        return -1, f"not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return -2, "timeout"


def main() -> None:
    root = repo_path(".")
    out = root / "reports" / "security"
    out.mkdir(parents=True, exist_ok=True)
    rep = TextReport("security_scan")

    rep.section("1. Dependencies (uv export -> pip-audit, CycloneDX SBOM)")
    req = out / "requirements_locked.txt"
    code, log = run(["uv", "export", "--all-extras", "--format", "requirements-txt", "--no-emit-project",
                     "-o", str(req)], root)  # fmt: skip
    rep.log(f"uv export: exit {code}; {sum(1 for x in req.read_text(encoding='utf-8').splitlines() if '==' in x)} "
            "pinned packages" if code == 0 else f"uv export failed: {log[-500:]}")
    if code == 0:
        code, log = run(["uvx", "pip-audit", "--require-hashes", "--disable-pip", "-r", str(req), "-f", "json",
                         "-o", str(out / "pip_audit.json")], root)  # fmt: skip
        try:
            data = json.loads((out / "pip_audit.json").read_text(encoding="utf-8"))
            vulns = [(d["name"], d["version"], v["id"], ",".join(v.get("fix_versions", [])))
                     for d in data.get("dependencies", []) for v in d.get("vulns", [])]  # fmt: skip
            rep.log(f"pip-audit: {len(data.get('dependencies', []))} packages audited, {len(vulns)} known "
                    f"vulnerabilities")
            for v in vulns[:30]:
                rep.log(f"  {v[0]} {v[1]}: {v[2]} (fixed in: {v[3] or 'no fix yet'})")
        except (OSError, json.JSONDecodeError):
            rep.log(f"pip-audit did not produce a report (exit {code}): {log[-800:]}")
        code, log = run(["uvx", "pip-audit", "--require-hashes", "--disable-pip", "-r", str(req), "-f",
                         "cyclonedx-json", "-o", str(out / "sbom.cdx.json")], root)  # fmt: skip
        if (out / "sbom.cdx.json").exists():
            sbom = json.loads((out / "sbom.cdx.json").read_text(encoding="utf-8"))
            rep.log(f"SBOM (CycloneDX): {len(sbom.get('components', []))} components -> reports/security/sbom.cdx.json")

    rep.section("2. Code (bandit, medium severity and above)")
    code, log = run(["uvx", "bandit", "-r", "src", "scripts", "-ll", "-f", "json", "-o", str(out / "bandit.json")],
                    root)  # fmt: skip
    try:
        b = json.loads((out / "bandit.json").read_text(encoding="utf-8"))
        res = b.get("results", [])
        rep.log(f"bandit: {len(res)} findings (medium+); by test: "
                f"{dict(pd_count([r['test_id'] + ' ' + r['test_name'] for r in res]))}")
        for r in res[:15]:
            rep.log(f"  {r['filename']}:{r['line_number']} {r['test_id']} {r['issue_severity']}/"
                    f"{r['issue_confidence']}: {r['issue_text'][:120]}")
    except (OSError, json.JSONDecodeError):
        rep.log(f"bandit did not produce a report (exit {code}): {log[-800:]}")

    rep.section("3. Secrets in the git history (gitleaks)")
    if shutil.which("gitleaks"):
        args = ["gitleaks", "git", "--redact", "--report-format", "json", "--report-path", str(out / "gitleaks.json"),
                "."]  # fmt: skip
        code, log = run(args, root)
        if "unknown command" in log:  # gitleaks before v8.19 has `detect` instead of `git`
            code, log = run(["gitleaks", "detect", "--redact", "--report-format", "json", "--report-path",
                             str(out / "gitleaks.json"), "--source", "."], root)  # fmt: skip
        try:
            leaks = json.loads((out / "gitleaks.json").read_text(encoding="utf-8")) or []
            rep.log(f"gitleaks: {len(leaks)} potential secrets (values redacted)")
            for x in leaks[:15]:
                commit = str(x.get("Commit"))[:8]
                rep.log(f"  {x.get('File')}:{x.get('StartLine')} rule {x.get('RuleID')} commit {commit}")
        except (OSError, json.JSONDecodeError):
            rep.log(f"gitleaks exit {code}: {log[-500:]}")
    else:
        rep.log("gitleaks not installed: skipped (install it from its official releases, then re-run)")

    rep.section("4. Container and CI configuration (trivy config)")
    if shutil.which("trivy"):
        code, log = run(["trivy", "--version"], root)
        rep.log(log.strip().splitlines()[0] if log.strip() else "trivy version unknown")
        code, log = run(["trivy", "config", "--format", "table", "--output", str(out / "trivy_config.txt"), "."], root)
        txt = (out / "trivy_config.txt").read_text(encoding="utf-8") if (out / "trivy_config.txt").exists() else log
        rep.log(txt[:3000])
    else:
        rep.log("trivy not installed: skipped")
    rep.save()


def pd_count(items: list[str]) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for i in items:
        counts[i] = counts.get(i, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


if __name__ == "__main__":
    main()
