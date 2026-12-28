"""Project 2C, step 20c: is a vulnerable dependency actually used by our code? (reachability, first level)

Run from the repository root (no API call, no network):
    uv run --no-project python scripts/security_reachability.py
Reads:   reports/security/pip_audit.json (written by security_scan.py), the code under src/ and scripts/
Writes:  reports/security/reachability.txt

A vulnerability matters if the vulnerable code can run with data an attacker controls. Three questions per package:
1. who brings it in? `uv tree --invert --package X` lists the chain of dependencies that requires it;
2. do WE import it? lines of src/ and scripts/ that import the package;
3. do we call the vulnerable functions? lines matching the function names named in the advisory (VULN_CALLS).
This is first-level reachability (direct calls in our code). A dependency may still call the vulnerable function
for us (orjson inside a tracing library): that is why the triage file says "indirect" and what data flows there.
Tools that follow calls into dependencies exist (call-graph analysis, e.g. in commercial SCA tools); not used here.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VULN_CALLS = {  # functions named in the advisories of the step-19 scan
    "lightgbm": [r"lgb\.Booster\(", r"model_file\s*=", r"pred_contrib\s*=\s*True"],
    "orjson": [r"orjson\.(dumps|loads)\("],
    "pillow": [r"ImageMath", r"Image\.open\("],
}
IMPORT_NAME = {"pillow": "PIL"}


def main() -> None:
    audit = json.loads((ROOT / "reports" / "security" / "pip_audit.json").read_text(encoding="utf-8"))
    pkgs = sorted({d["name"].lower() for d in audit.get("dependencies", []) if d.get("vulns")})
    files = [p for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py")]
    lines: list[str] = []
    for pkg in pkgs:
        lines.append(f"=== {pkg} " + "=" * 60)
        p = subprocess.run(["uv", "tree", "--invert", "--package", pkg], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")  # nosec B603 B607 - fixed command, no shell
        lines.append("1. required by (uv tree --invert):")
        lines += ["   " + x for x in (p.stdout or p.stderr).strip().splitlines()[:25]]
        mod = IMPORT_NAME.get(pkg, pkg)
        imp = re.compile(rf"^\s*(import {mod}\b|from {mod}\b)")
        calls = [re.compile(c) for c in VULN_CALLS.get(pkg, [])]
        found_imp, found_call = [], []
        for f in files:
            for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                rel = f"{f.relative_to(ROOT).as_posix()}:{i}"
                if imp.search(line):
                    found_imp.append(f"{rel}: {line.strip()[:100]}")
                if any(c.search(line) for c in calls):
                    found_call.append(f"{rel}: {line.strip()[:100]}")
        lines.append(f"2. imported by our code: {len(found_imp)} line(s)")
        lines += ["   " + x for x in found_imp[:15]]
        lines.append(f"3. calls to the functions named in the advisory: {len(found_call)} line(s)")
        lines += ["   " + x for x in found_call[:15]]
    out = ROOT / "reports" / "security" / "reachability.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> written to {out}")


if __name__ == "__main__":
    main()
