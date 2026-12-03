#!/usr/bin/env python3
"""Verify `# acp-ext:` hook inventory, per-file diff budgets, and runtime neutrality.

Checks:
1. Every file in `docs/fork/acp-extension-hooks.md` has the exact count of
   `# acp-ext:` tags found in `omnigent/`, and no unlisted file carries a tag.
2. Per-file changed lines (added + removed) against the base ref — excluding
   commits whose subject contains `[upstream-fix]` and commits reachable from
   exempt refs (such as the I0 upstream-fix branches) — stay within the table
   budget on both linear and merge-commit integration branches.
3. No Omnigent runtime file under `omnigent/` names product-specific fork
   identifiers.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INVENTORY_REL_PATH = "docs/fork/acp-extension-hooks.md"
INVENTORY_PATH = REPO_ROOT / INVENTORY_REL_PATH
ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|")
TAG_RE = re.compile(r"#\s*acp-ext:")

# Product-specific identifiers that must never appear in generic runtime code.
_FORBIDDEN_RUNTIME_TERMS = ("vitrine", "com.datadog.vitrine")

# Upstream-fix (I0) branches excluded from fork hook budgets when present locally.
DEFAULT_EXEMPT_REFS: tuple[str, ...] = (
    "origin/nick.isaacs/vit-2220-i0a-fix-run-turn-race-f16e92e8",
    "nick.isaacs/vit-2220-i0a-fix-run-turn-race-f16e92e8",
    "origin/nick.isaacs/i0b-merge-protocol-extensions-per-kind-19e9e62c",
    "nick.isaacs/i0b-merge-protocol-extensions-per-kind-19e9e62c",
    "origin/nick.isaacs/vit-2220-i0d-orphaned-acp-requests-ce08e846",
    "nick.isaacs/vit-2220-i0d-orphaned-acp-requests-ce08e846",
)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _resolve_ref(root: Path, ref: str) -> str | None:
    res = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    return res.stdout.strip()


def parse_inventory_text(text: str) -> dict[str, tuple[int, int]]:
    """Parse inventory markdown -> ``{repo_rel_file: (budget, expected_tag_count)}``."""
    entries: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        match = ROW_RE.match(line.strip())
        if match:
            entries[match.group(1)] = (int(match.group(2)), int(match.group(3)))
    return entries


def parse_inventory(path: Path) -> dict[str, tuple[int, int]]:
    """Parse ``path`` -> ``{repo_rel_file: (budget, expected_tag_count)}``."""
    return parse_inventory_text(path.read_text(encoding="utf-8"))


def parse_inventory_for_ref(root: Path, head: str | None) -> dict[str, tuple[int, int]]:
    """Read the hook inventory from disk (when ``head is None``) or from git ``head``."""
    if head is None:
        return parse_inventory(root / INVENTORY_REL_PATH)
    return parse_inventory_text(_git(root, "show", f"{head}:{INVENTORY_REL_PATH}"))


def _check_source_text(
    rel: str,
    text: str,
    touched_files: set[str],
    counts: dict[str, int],
    neutrality_errors: list[str],
) -> None:
    tag_count = sum(1 for line in text.splitlines() if TAG_RE.search(line))
    if tag_count:
        counts[rel] = tag_count
    if rel in touched_files:
        lowered = text.lower()
        for term in _FORBIDDEN_RUNTIME_TERMS:
            if term in lowered:
                neutrality_errors.append(f"{rel}: contains forbidden runtime term {term!r}")


def scan_runtime_tags(
    root: Path,
    touched_files: set[str],
    *,
    head: str | None = None,
) -> tuple[dict[str, int], list[str]]:
    """Count `# acp-ext:` tags under `omnigent/` and check neutrality of touched files."""
    counts: dict[str, int] = {}
    neutrality_errors: list[str] = []
    if head is None:
        omnigent_dir = root / "omnigent"
        if not omnigent_dir.exists():
            return counts, neutrality_errors
        for py_path in sorted(omnigent_dir.rglob("*.py")):
            rel = py_path.relative_to(root).as_posix()
            text = py_path.read_text(encoding="utf-8")
            _check_source_text(rel, text, touched_files, counts, neutrality_errors)
        return counts, neutrality_errors

    tree_entries = _git(root, "ls-tree", "-r", "--name-only", head, "--", "omnigent").splitlines()
    for rel in sorted(p for p in tree_entries if p.endswith(".py")):
        text = _git(root, "show", f"{head}:{rel}")
        _check_source_text(rel, text, touched_files, counts, neutrality_errors)
    return counts, neutrality_errors


def resolve_default_base(root: Path) -> str:
    """Find the nearest stacked base ref (I0a branch, upstream/main, origin/main, or main)."""
    for candidate in (
        "origin/nick.isaacs/vit-2220-i0a-fix-run-turn-race-f16e92e8",
        "upstream/main",
        "origin/main",
        "main",
    ):
        if _resolve_ref(root, candidate) is not None:
            return candidate
    raise RuntimeError("Could not resolve a git base ref; pass --base <ref>.")


def resolve_exempt_refs(
    root: Path,
    explicit_refs: Sequence[str] = (),
    *,
    use_defaults: bool = True,
) -> list[str]:
    """Resolve explicit (strict) and default (best-effort) exempt refs to commit SHAs."""
    resolved: list[str] = []
    seen: set[str] = set()
    if use_defaults:
        for ref in DEFAULT_EXEMPT_REFS:
            sha = _resolve_ref(root, ref)
            if sha is not None and sha not in seen:
                seen.add(sha)
                resolved.append(sha)
    for ref in explicit_refs:
        sha = _resolve_ref(root, ref)
        if sha is None:
            raise RuntimeError(f"Could not resolve --exempt-ref {ref!r}.")
        if sha not in seen:
            seen.add(sha)
            resolved.append(sha)
    return resolved


def _is_clean_merge(root: Path, sha: str) -> bool:
    """Return True when merge commit ``sha`` introduces no combined-diff hunks of its own."""
    return not _git(root, "show", "--cc", "--format=", sha).strip()


def _ancestors_in_range(
    start: str,
    parents_by_sha: dict[str, list[str]],
    in_range: set[str],
) -> set[str]:
    visited: set[str] = set()
    stack = [start]
    while stack:
        cur = stack.pop()
        if cur in visited or cur not in in_range:
            continue
        visited.add(cur)
        for parent in parents_by_sha.get(cur, ()):
            if parent in in_range and parent not in visited:
                stack.append(parent)
    return visited


def _diff_numstat(root: Path, left: str, right: str) -> dict[str, int]:
    totals: dict[str, int] = {}
    _accumulate_numstat(totals, _git(root, "diff", "--numstat", f"{left}..{right}").splitlines())
    return totals


def _subtract_totals(totals: dict[str, int], delta: dict[str, int]) -> None:
    for path, count in delta.items():
        if path in totals:
            remaining = totals[path] - count
            if remaining > 0:
                totals[path] = remaining
            else:
                del totals[path]


def changed_lines_by_file(
    root: Path,
    base: str,
    *,
    head: str = "HEAD",
    exempt_refs: Sequence[str] = (),
) -> dict[str, int]:
    """Return per-file (added + removed) lines from ``base..head`` excluding exempt commits.

    Excludes commits whose subject contains ``[upstream-fix]`` as well as commits
    reachable from any ref in ``exempt_refs``. Advances the effective diff baseline
    past any purely-excluded ancestry prefix (including clean merges of exempt
    branches) so merge-commit DAGs never double-count merged branches or lose
    conflict-resolution edits made in non-exempt merges.
    """
    merge_base = _git(root, "merge-base", base, head).strip()
    log_lines = _git(
        root,
        "log",
        "--topo-order",
        "--reverse",
        "--format=%H%x1f%P%x1f%s",
        f"{merge_base}..{head}",
    ).splitlines()

    ordered_commits: list[str] = []
    parents_by_sha: dict[str, list[str]] = {}
    excluded: set[str] = set()
    for line in log_lines:
        if not line:
            continue
        sha, parents_str, subject = line.split("\x1f", 2)
        ordered_commits.append(sha)
        parents_by_sha[sha] = parents_str.split() if parents_str else []
        if "[upstream-fix]" in subject:
            excluded.add(sha)

    in_range = set(ordered_commits)
    resolved_exempt = [sha for ref in exempt_refs if (sha := _resolve_ref(root, ref)) is not None]
    if resolved_exempt and in_range:
        exempt_commits = _git(root, "rev-list", *resolved_exempt, f"^{merge_base}").splitlines()
        excluded.update(sha for sha in exempt_commits if sha in in_range)

    if not excluded:
        return _diff_numstat(root, merge_base, head)

    # Identify commits whose entire in-range ancestry is excluded (purely-excluded
    # prefix). Clean merges whose parents are all purely excluded join the prefix so
    # an integration branch that merged I0a + I0b + I0d first collapses to one tip.
    pure_prefix: set[str] = set()
    for sha in ordered_commits:
        parents = parents_by_sha[sha]
        parents_all_pure = all((p not in in_range) or (p in pure_prefix) for p in parents)
        if not parents_all_pure:
            continue
        if sha in excluded:
            pure_prefix.add(sha)
        elif len(parents) >= 2 and _is_clean_merge(root, sha):
            excluded.add(sha)
            pure_prefix.add(sha)

    # Find maximal tips of pure_prefix (commits in pure_prefix with no child in pure_prefix).
    pure_parents: set[str] = set()
    for sha in pure_prefix:
        for parent in parents_by_sha[sha]:
            if parent in pure_prefix:
                pure_parents.add(parent)
    prefix_tips = [
        sha for sha in ordered_commits if sha in pure_prefix and sha not in pure_parents
    ]

    # Pick the largest pure-prefix tip as the effective baseline so git diff naturally
    # excludes its entire history while preserving conflict-resolution edits in merges.
    accounted: set[str] = set()
    effective_base = merge_base
    if prefix_tips:
        tip_ancestors = {
            tip: _ancestors_in_range(tip, parents_by_sha, in_range) for tip in prefix_tips
        }
        prefix_tips.sort(key=lambda tip: (-len(tip_ancestors[tip]), tip))
        effective_base = prefix_tips[0]
        accounted = set(tip_ancestors[effective_base])
    else:
        tip_ancestors = {}

    totals = _diff_numstat(root, effective_base, head)

    # Subtract any additional independent pure-prefix tips without double-subtracting
    # commits already covered by effective_base or an earlier tip.
    for tip in prefix_tips[1:]:
        unaccounted = tip_ancestors[tip] - accounted
        if not unaccounted:
            continue
        boundary = {
            parent
            for sha in unaccounted
            for parent in parents_by_sha[sha]
            if parent not in unaccounted
        }
        if len(boundary) == 1:
            _subtract_totals(totals, _diff_numstat(root, next(iter(boundary)), tip))
        else:
            for sha in ordered_commits:
                if sha in unaccounted and len(parents_by_sha[sha]) == 1:
                    _subtract_totals(totals, _diff_numstat(root, parents_by_sha[sha][0], sha))
        accounted.update(unaccounted)

    # Subtract remaining excluded commits (e.g. mid-branch [upstream-fix] commits),
    # collapsing linear chains so consecutive excluded commits do not double-subtract.
    remaining = {sha for sha in excluded if sha not in accounted}
    if remaining:
        single_parent_remaining = {sha for sha in remaining if len(parents_by_sha[sha]) == 1}
        children_in_remaining: dict[str, list[str]] = {sha: [] for sha in single_parent_remaining}
        for sha in single_parent_remaining:
            parent = parents_by_sha[sha][0]
            if parent in single_parent_remaining:
                children_in_remaining[parent].append(sha)

        visited_remaining: set[str] = set()
        for sha in ordered_commits:
            if sha not in single_parent_remaining or sha in visited_remaining:
                continue
            parent = parents_by_sha[sha][0]
            if parent in single_parent_remaining and len(children_in_remaining[parent]) == 1:
                continue
            span_start_parent = parent
            span_end = sha
            visited_remaining.add(sha)
            while len(children_in_remaining[span_end]) == 1:
                nxt = children_in_remaining[span_end][0]
                if nxt in visited_remaining:
                    break
                span_end = nxt
                visited_remaining.add(nxt)
            _subtract_totals(totals, _diff_numstat(root, span_start_parent, span_end))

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
    parser.add_argument(
        "--head",
        default=None,
        help="Git head ref to inspect (default: working tree / HEAD)",
    )
    parser.add_argument(
        "--exempt-ref",
        action="append",
        default=[],
        help="Git ref whose commits are exempt from hook line budgets (repeatable)",
    )
    parser.add_argument(
        "--no-default-exempt-refs",
        action="store_true",
        help="Disable automatic exemption of default I0 upstream-fix refs",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print per-file changed-line and budget summary",
    )
    args = parser.parse_args(argv)

    head_ref = args.head or "HEAD"
    inventory = parse_inventory_for_ref(REPO_ROOT, args.head)
    base = args.base or resolve_default_base(REPO_ROOT)
    exempt_refs = resolve_exempt_refs(
        REPO_ROOT,
        args.exempt_ref,
        use_defaults=not args.no_default_exempt_refs,
    )
    diffs = changed_lines_by_file(REPO_ROOT, base, head=head_ref, exempt_refs=exempt_refs)
    actual_tags, neutrality_errors = scan_runtime_tags(REPO_ROOT, set(diffs), head=args.head)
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
        if args.verbose:
            print(f"{path}: {changed}/{budget} lines (tags={actual_tags.get(path, 0)})")
        if changed > budget:
            errors.append(f"{path}: changed {changed} lines > budget {budget} (base {base})")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(
        f"OK: {len(inventory)} hooked files match inventory tags and line budgets "
        f"(base={base}, head={head_ref})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
