"""A tiny text report: every line is printed to the terminal AND kept, then written to reports/<name>.txt.

Why plain text: the outputs are read by a human (and pasted into a conversation), diffed between runs with Git,
and quoted in the validation report. A text file is the simplest thing that does all three.
"""

from __future__ import annotations

from pathlib import Path

from fincrime.common.config import repo_path


class TextReport:
    def __init__(self, name: str) -> None:
        self.name = name
        self.lines: list[str] = []

    def log(self, *parts: object) -> None:
        """Print and keep one line (parts are joined with spaces, like print)."""
        line = " ".join(str(p) for p in parts)
        print(line)
        self.lines.append(line)

    def section(self, title: str) -> None:
        """Visible section header, to make the report easy to scan."""
        self.log("")
        self.log(f"=== {title} " + "=" * max(0, 70 - len(title)))

    def save(self, folder: str = "reports") -> Path:
        out = repo_path(folder) / f"{self.name}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"\n-> report written to {out}")
        return out
