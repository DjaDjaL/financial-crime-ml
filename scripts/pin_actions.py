"""Project 2C, step 19c: pin the GitHub Actions of the workflows to full commit SHAs.

Run from the repository root (needs internet; no token needed for public actions):
    uv run python scripts/pin_actions.py            # shows what would change
    uv run python scripts/pin_actions.py --write    # rewrites .github/workflows/*.yml

Why. `uses: owner/action@v5` follows a TAG, and whoever controls the action's repository can move a tag to new code.
In March 2026, 76 of 77 tags of aquasecurity/trivy-action were force-pushed to a credential stealer; workflows pinned
to a commit SHA were not affected. A SHA cannot be moved: `uses: owner/action@<40 hex> # v5` keeps the readable tag
as a comment. Pinning freezes the code you reviewed; update deliberately (re-run this script after checking the
action's release notes), or let Dependabot propose the updates.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

USES = re.compile(r"^(\s*-?\s*uses:\s*)([\w.-]+/[\w./-]+)@([\w.-]+)\s*$", re.M)


def resolve(repo: str, tag: str) -> str:
    """Commit SHA a tag points to now (annotated tags are dereferenced)."""
    owner_repo = "/".join(repo.split("/")[:2])  # owner/repo/subdir@tag -> owner/repo
    url = f"https://api.github.com/repos/{owner_repo}/git/ref/tags/{tag}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"}),
                                timeout=20) as r:  # noqa: S310 - fixed https host  # fmt: skip
        obj = json.load(r)["object"]
    if obj["type"] == "tag":  # annotated tag: one more hop to the commit
        with urllib.request.urlopen(obj["url"], timeout=20) as r:  # noqa: S310
            obj = json.load(r)["object"]
    return obj["sha"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for wf in sorted(Path(".github/workflows").glob("*.y*ml")):
        text = wf.read_text(encoding="utf-8")

        def pin(m: re.Match, wf: Path = wf) -> str:
            prefix, repo, ref = m.groups()
            if re.fullmatch(r"[0-9a-f]{40}", ref):
                return m.group(0)  # already pinned
            sha = resolve(repo, ref)
            print(f"{wf.name}: {repo}@{ref} -> {sha}")
            return f"{prefix}{repo}@{sha} # {ref}"

        new = USES.sub(pin, text)
        if args.write and new != text:
            wf.write_text(new, encoding="utf-8")
            print(f"  written: {wf}")
    if not args.write:
        print("dry run: add --write to rewrite the workflows")


if __name__ == "__main__":
    main()
