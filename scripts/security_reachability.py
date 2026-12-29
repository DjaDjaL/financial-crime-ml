"""Project 2C, steps 20c-21: is a vulnerable dependency actually used by our code? (reachability, first level)

Run from the repository root (no API call, no network):
    uv run --no-project python scripts/security_reachability.py
Reads:   reports/security/pip_audit.json (written by security_scan.py), the code under src/ and scripts/
Writes:  reports/security/reachability.txt

A vulnerability matters if the vulnerable code can run with data an attacker controls. Three questions per package:
1. who brings it in? `uv tree --invert --package X` lists the chain of dependencies that requires it;
2. do WE import it? import statements in src/ and scripts/;
3. do we call the vulnerable functions, and where does their input come from? call sites of the functions named in
   the advisory, each tagged with its zone: "serving" (src/fincrime/serving: the API, which loads model files) or
   "offline" (training and analysis code, run by us on files we produce).
Step 20 searched the text with regular expressions: 13 "calls" for LightGBM, but some were docstrings and comments,
and the pillow pattern matched this script's own pattern list. Step 21 parses the code (ast, standard library):
only real import statements and real calls count, comments and strings are ignored.
4. (step 21, any package) every place where our code DESERIALIZES a file into Python objects: joblib.load, pickle,
   torch.load, MLflow load_model. These run code from the file if it was tampered with, whatever the CVE list says,
   and bandit does not flag joblib (its pickle check B301 lists pickle, dill, shelve... not joblib).
This is still first-level reachability (calls written in our code). A dependency may call the vulnerable function
for us (orjson inside LangChain / LangSmith): that is what "indirect" means in the triage file. Tools that follow
calls into dependencies exist (call-graph analysis in some commercial SCA tools); not used here.
"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPORT_NAME = {"pillow": "PIL"}
# functions named in the advisories of the step-19 scan: (function or method name, required keyword or None)
VULN_CALLS = {
    "lightgbm": [("Booster", "model_file"), ("predict", "pred_contrib")],  # parse a text model; SHAP contributions
    "orjson": [("dumps", None), ("loads", None)],
    "pillow": [("eval", None), ("lambda_eval", None), ("unsafe_eval", None)],  # ImageMath entry points
}
CALL_NEEDS_MODULE = {"orjson": "orjson", "pillow": "ImageMath"}  # only count x.dumps(...) when x is that module
# (owner, function): loading these runs code from the file if it was replaced (pickle-based formats)
DESERIALIZE = {("joblib", "load"), ("pickle", "load"), ("pickle", "loads"), ("cloudpickle", "load"),
               ("torch", "load"), ("pyfunc", "load_model"), ("mlflow_model", "load"), ("pd", "read_pickle")}


def call_name(node: ast.Call) -> tuple[str, str | None]:
    """('predict', 'model') for model.predict(...), ('Booster', 'lgb') for lgb.Booster(...), ('f', None) for f()."""
    f = node.func
    if isinstance(f, ast.Attribute):
        owner = f.value.id if isinstance(f.value, ast.Name) else (f.value.attr if isinstance(f.value, ast.Attribute)
                                                                   else None)  # fmt: skip
        return f.attr, owner
    if isinstance(f, ast.Name):
        return f.id, None
    return "", None


def zone(rel: str) -> str:
    return "serving" if rel.startswith("src/fincrime/serving/") else "offline"


def scan_file(path: Path, rel: str, mod: str, pkg: str) -> tuple[list[str], list[str]]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return [], []
    src = path.read_text(encoding="utf-8", errors="replace").splitlines()
    imports, calls = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == mod for a in node.names):
            imports.append(f"{rel}:{node.lineno}: {src[node.lineno - 1].strip()[:100]}")
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == mod:
            imports.append(f"{rel}:{node.lineno}: {src[node.lineno - 1].strip()[:100]}")
        elif isinstance(node, ast.Call):
            name, owner = call_name(node)
            for fn, kw in VULN_CALLS.get(pkg, []):
                if name != fn or (kw and kw not in {k.arg for k in node.keywords}):
                    continue
                need = CALL_NEEDS_MODULE.get(pkg)
                if need and owner != need:
                    continue
                calls.append(f"[{zone(rel)}] {rel}:{node.lineno}: {src[node.lineno - 1].strip()[:95]}")
    return imports, calls


def deserialization_sites(files: list[Path]) -> list[str]:
    out = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text)
        except SyntaxError:
            continue
        src = text.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name, owner = call_name(node)
                if (owner, name) in DESERIALIZE:
                    out.append(f"[{zone(rel)}] {rel}:{node.lineno}: {src[node.lineno - 1].strip()[:95]}")
    return out


def main() -> None:
    audit = json.loads((ROOT / "reports" / "security" / "pip_audit.json").read_text(encoding="utf-8"))
    pkgs = sorted({d["name"].lower() for d in audit.get("dependencies", []) if d.get("vulns")})
    files = sorted(p for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py"))
    lines: list[str] = []
    for pkg in pkgs:
        lines.append(f"=== {pkg} " + "=" * 60)
        p = subprocess.run(["uv", "tree", "--invert", "--package", pkg], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")  # nosec B603 B607 - fixed command, no shell
        lines.append("1. required by (uv tree --invert):")
        lines += ["   " + x for x in (p.stdout or p.stderr).strip().splitlines()[:25]]
        mod = IMPORT_NAME.get(pkg, pkg)
        found_imp, found_call = [], []
        for f in files:
            i, c = scan_file(f, f.relative_to(ROOT).as_posix(), mod, pkg)
            found_imp += i
            found_call += c
        lines.append(f"2. imported by our code: {len(found_imp)} statement(s)")
        lines += ["   " + x for x in found_imp[:20]]
        n_serving = sum(x.startswith("[serving]") for x in found_call)
        lines.append(f"3. calls to the functions named in the advisory: {len(found_call)} "
                     f"({n_serving} in serving, {len(found_call) - n_serving} offline)")  # fmt: skip
        lines += ["   " + x for x in found_call[:20]]
    sites = deserialization_sites(files)
    n_serving = sum(x.startswith("[serving]") for x in sites)
    lines.append("=== deserialization of files (any package) " + "=" * 30)
    lines.append(f"4. {len(sites)} call(s) that rebuild Python objects from a file ({n_serving} in serving, "
                 f"{len(sites) - n_serving} offline)")  # fmt: skip
    lines += ["   " + x for x in sites]
    out = ROOT / "reports" / "security" / "reachability.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
