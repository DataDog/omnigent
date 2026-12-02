#!/usr/bin/env python3
"""Verify `# acp-ext:` hook inventory, per-file diff budgets, and runtime neutrality.

Checks:
1. Every file in `docs/fork/acp-extension-hooks.md` has the exact count of
   `# acp-ext:` tags found in `omnigent/`, and no unlisted file carries a tag.
2. Per-file changed lines (added + removed) against the base ref (excluding
   commits whose subject contains `[upstream-fix]`) stay within the table budget.
3. No Omnigent runtime file under `omnigent/` names product-specific fork
   identifiers.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = REPO_ROOT / "docs" / "fork" / "acp-extension-hooks.md"
ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|")
TAG_RE = re.compile(r"#\s*acp-ext:")

# Product-specific identifiers that must never appear in generic runtime code.
_FORBIDDEN_RUNTIME_TERMS = ("vitrine", "com.datadog.vitrine")


def parse_inventory(path: Path) -> dict[str, tuple[int, int]]:
    """Parse ``path`` -> ``{repo_rel_file: (budget, expected_tag_count)}``."""
    entries: dict[str, tuple[int, int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = ROW_RE.match(line.strip())
        if match:
            entries[match.group(1)] = (int(match.group(2)), int(match.group(3)))
    return entries


def scan_runtime_tags(root: Path, touched_files: set[str]) -> tuple[dict[str, int], list[str]]:
    """Count `# acp-ext:` tags under `omnigent/` and check neutrality of touched files."""
    counts: dict[str, int] = {}
    neutrality_errors: list[str] = []
    for py_path in sorted((root / "omnigent").rglob("*.py")):
        rel = py_path.relative_to(root).as_posix()
        text = py_path.read_text(encoding="utf-8")
        tag_count = sum(1 for line in text.splitlines() if TAG_RE.search(line))
        if tag_count:
            counts[rel] = tag_count
        if rel in touched_files:
            lowered = text.lower()
            for term in _FORBIDDEN_RUNTIME_TERMS:
                if term in lowered:
                    neutrality_errors.append(f"{rel}: contains forbidden runtime term {term!r}")
    return counts, neutrality_errors


def resolve_default_base(root: Path) -> str:
    """Find the nearest stacked base ref (I0a branch, upstream/main, origin/main, or main)."""
    for candidate in (
        "origin/nick.isaacs/vit-2220-i0a-fix-run-turn-race-f16e92e8",
        "upstream/main",
        "origin/main",
        "main",
    ):
        res = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", candidate],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return candidate
    raise RuntimeError("Could not resolve a git base ref; pass --base <ref>.")


def changed_lines_by_file(root: Path, base: str) -> dict[str, int]:
    """Return per-file (added + removed) lines from ``base..HEAD`` excluding `[upstream-fix]`."""
    commits = subprocess.run(
        ["git", "log", "--reverse", "--format=%H %s", f"{base}..HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    excluded = {line.split(" ", 1)[0] for line in commits if "[upstream-fix]" in line}
    totals: dict[str, int] = {}
    if not excluded:
        numstat = subprocess.run(
            ["git", "diff", "--numstat", f"{base}...HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        _accumulate_numstat(totals, numstat)
        return totals
    span_base = subprocess.run(
        ["git", "merge-base", base, "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    span_end: str | None = None
    for line in commits:
        sha, _, _subject = line.partition(" ")
        if sha in excluded:
            if span_end is not None:
                numstat = subprocess.run(
                    ["git", "diff", "--numstat", f"{span_base}..{span_end}"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.splitlines()
                _accumulate_numstat(totals, numstat)
                span_end = None
            span_base = sha
        else:
            span_end = sha
    if span_end is not None:
        numstat = subprocess.run(
            ["git", "diff", "--numstat", f"{span_base}..{span_end}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        _accumulate_numstat(totals, numstat)
    return totals


def _accumulate_numstat(totals: dict[str, int], lines: list[str]) -> None:
    for line in lines:
        parts = line.split("\t")
        if len(parts) < 3 or parts[0] == "-" or parts[1] == "-":
            continue
        path = parts[2]
        totals[path] = totals.get(path, 0) + int(parts[0]) + int(parts[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=None, help="Git base ref for line budget checks")
    args = parser.parse_args(argv)

    inventory = parse_inventory(INVENTORY_PATH)
    base = args.base or resolve_default_base(REPO_ROOT)
    diffs = changed_lines_by_file(REPO_ROOT, base)
    actual_tags, neutrality_errors = scan_runtime_tags(REPO_ROOT, set(diffs))
    errors: list[str] = list(neutrality_errors)

    for path, (_budget, expected_tags) in sorted(inventory.items()):
        got = actual_tags.get(path, 0)
        if got != expected_tags:
            errors.append(
                f"{path}: expected {expected_tags} `# acp-ext:` tags per inventory, found {got}"
            )
    for path, got in sorted(actual_tags.items()):
        if path not in inventory:
            errors.append(
                f"{path}: has {got} `# acp-ext:` tag(s) but is missing from {INVENTORY_PATH.name}"
            )
    for path, (budget, _tags) in sorted(inventory.items()):
        changed = diffs.get(path, 0)
        if changed > budget:
            errors.append(f"{path}: changed {changed} lines > budget {budget} (base {base})")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: {len(inventory)} hooked files match inventory tags and line budgets (base={base})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
