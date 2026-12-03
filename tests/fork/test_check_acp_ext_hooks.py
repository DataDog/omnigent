"""Unit tests for scripts/fork/check_acp_ext_hooks.py."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "fork" / "check_acp_ext_hooks.py"


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_acp_ext_hooks", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _init_repo(repo: Path) -> None:
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "omnigent").mkdir(parents=True)
    (repo / "docs" / "fork").mkdir(parents=True)
    (repo / "omnigent" / "target.py").write_text(
        "\n".join(f"line_{i} = {i}" for i in range(1, 21)) + "\n",
        encoding="utf-8",
    )
    (repo / "omnigent" / "other.py").write_text(
        "\n".join(f"other_{i} = {i}" for i in range(1, 15)) + "\n",
        encoding="utf-8",
    )
    (repo / "docs" / "fork" / "acp-extension-hooks.md").write_text(
        "| File | Budget | Tags | Anchors |\n"
        "|---|---:|---:|---|\n"
        "| `omnigent/target.py` | 10 | 1 | hook |\n"
        "| `omnigent/other.py` | 10 | 0 | reserved |\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")


def test_linear_branch_excludes_upstream_fix_commits(tmp_path: Path) -> None:
    checker = _load_checker()
    _init_repo(tmp_path)
    _git(tmp_path, "checkout", "-b", "feature")

    target = tmp_path / "omnigent" / "target.py"
    lines = target.read_text(encoding="utf-8").splitlines()
    lines.extend(["feat_1 = 1  # acp-ext: demo", "feat_2 = 2", "feat_3 = 3", "feat_4 = 4"])
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: add hook")

    lines = ["fix_a = 1", "fix_b = 2", "fix_c = 3", "fix_d = 4", *lines]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "refactor: extract helper [upstream-fix]")

    lines[0] = "fix_a = 100"
    lines.insert(4, "fix_e = 5")
    lines.insert(5, "fix_f = 6")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "refactor: polish helper [upstream-fix]")

    lines.extend(["feat_5 = 5", "feat_6 = 6"])
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: follow-up hook")

    diffs = checker.changed_lines_by_file(tmp_path, "main")
    assert diffs["omnigent/target.py"] == 6


def test_edit_then_trim_across_upstream_fix_counts_only_net_diff(tmp_path: Path) -> None:
    checker = _load_checker()
    _init_repo(tmp_path)
    _git(tmp_path, "checkout", "-b", "feature")

    target = tmp_path / "omnigent" / "target.py"
    other = tmp_path / "omnigent" / "other.py"
    base_target = target.read_text(encoding="utf-8").splitlines()
    base_other = other.read_text(encoding="utf-8").splitlines()

    # Commit 1: add 14 lines to target.py and 10 lines to other.py.
    target.write_text(
        "\n".join([*base_target, *[f"draft_{i} = {i}" for i in range(14)]]) + "\n",
        encoding="utf-8",
    )
    other.write_text(
        "\n".join([*base_other, *[f"other_draft_{i} = {i}" for i in range(10)]]) + "\n",
        encoding="utf-8",
    )
    _git(tmp_path, "commit", "-am", "feat: initial large draft")

    # Commit 2: [upstream-fix] commit in range adding 5 lines to target.py.
    after_c1 = target.read_text(encoding="utf-8").splitlines()
    target.write_text(
        "\n".join([*[f"upfix_{i} = {i}" for i in range(5)], *after_c1]) + "\n",
        encoding="utf-8",
    )
    _git(tmp_path, "commit", "-am", "fix: upstream prep [upstream-fix]")

    # Commit 3: trim target.py down to 4 net feature lines and revert other.py completely.
    target.write_text(
        "\n".join(
            [
                *[f"upfix_{i} = {i}" for i in range(5)],
                *base_target,
                *[f"draft_{i} = {i}" for i in range(4)],
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    other.write_text("\n".join(base_other) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "refactor: trim draft back down")

    diffs = checker.changed_lines_by_file(tmp_path, "main")
    # Must measure net remaining change (4 and 0), not churn (14 + 10 = 24 and 10 + 10 = 20).
    assert diffs["omnigent/target.py"] == 4
    assert diffs.get("omnigent/other.py", 0) == 0


@pytest.mark.parametrize("adjacent", [False, True])
def test_feature_replacing_upstream_fix_line_is_not_undercounted(
    tmp_path: Path, adjacent: bool
) -> None:
    checker = _load_checker()
    _init_repo(tmp_path)
    _git(tmp_path, "checkout", "-b", "feature")

    target = tmp_path / "omnigent" / "target.py"
    base_lines = target.read_text(encoding="utf-8").splitlines()

    # Commit 1 (feature): add 1 line.
    c1_lines = [*base_lines, "feature = 1"] if adjacent else ["feature = 1", *base_lines]
    target.write_text("\n".join(c1_lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: add feature line")

    # Commit 2 ([upstream-fix]): add 1 helper line.
    c2_lines = [*c1_lines, "helper = 1"]
    target.write_text("\n".join(c2_lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "fix: add helper [upstream-fix]")

    # Commit 3 (feature): replace helper = 1 with helper = 2 (+1/-1 against exempt baseline).
    c3_lines = [*c1_lines, "helper = 2"]
    target.write_text("\n".join(c3_lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: customize helper")

    # Relative to (base + helper=1), HEAD adds feature=1 (+1) and replaces helper=1->2 (+1/-1) = 3.
    diffs = checker.changed_lines_by_file(tmp_path, "main")
    assert diffs["omnigent/target.py"] == 3


def test_unreplayable_exempt_overlap_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checker = _load_checker()
    _init_repo(tmp_path)
    target = tmp_path / "omnigent" / "target.py"
    target.write_text("name = 1\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "reset target to minimal base")
    _git(tmp_path, "checkout", "-b", "feature")

    # Feature replaces base with text absent from effective_base.
    target.write_text("helper = 0\nfeature = 1  # acp-ext: demo\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: rewrite target")

    # Mid-branch [upstream-fix] edits the feature-invented line (unreplayable onto base).
    target.write_text("helper = 1\nfeature = 1  # acp-ext: demo\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "fix: bump helper [upstream-fix]")

    # Later feature commit edits that same line again.
    target.write_text("helper = 2\nfeature = 1  # acp-ext: demo\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: customize helper")

    with pytest.raises(checker.ExemptReplayError, match=r"omnigent/target\.py"):
        checker.changed_lines_by_file(tmp_path, "main")

    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "INVENTORY_PATH", tmp_path / checker.INVENTORY_REL_PATH)
    rc = checker.main(["--base", "main", "--no-default-exempt-refs"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "omnigent/target.py" in captured.err
    assert "cannot replay exempt span" in captured.err


def test_exempt_replay_does_not_mutate_git_objects_or_index(tmp_path: Path) -> None:
    checker = _load_checker()
    _init_repo(tmp_path)
    _git(tmp_path, "checkout", "-b", "feature")

    target = tmp_path / "omnigent" / "target.py"
    base_lines = target.read_text(encoding="utf-8").splitlines()
    c1 = ["feature = 1", *base_lines]
    target.write_text("\n".join(c1) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: add feature line")

    c2 = [*c1, "helper = 1"]
    target.write_text("\n".join(c2) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "fix: add helper [upstream-fix]")

    c3 = [*c1, "helper = 2"]
    target.write_text("\n".join(c3) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: update helper")

    # Set old mtimes on all loose objects and .git/index so any freshening is observable.
    git_dir = tmp_path / ".git"
    objects_dir = git_dir / "objects"
    tracked = [git_dir / "index", *(p for p in objects_dir.rglob("*") if p.is_file())]
    old_ns = 1_600_000_000_000_000_000
    for path in tracked:
        os.utime(path, ns=(old_ns, old_ns))
    before_mtimes = {path: path.stat().st_mtime_ns for path in tracked}
    before_files = set(objects_dir.rglob("*"))

    diffs = checker.changed_lines_by_file(tmp_path, "main")
    assert diffs["omnigent/target.py"] == 3

    after_files = set(objects_dir.rglob("*"))
    assert after_files == before_files
    for path, before_mtime in before_mtimes.items():
        assert path.stat().st_mtime_ns == before_mtime


@pytest.mark.parametrize(("move_helper", "expected_diff"), [(False, 1), (True, 3)])
def test_adjacent_insertion_maps_offset_onto_surviving_baseline(
    tmp_path: Path,
    move_helper: bool,
    expected_diff: int,
) -> None:
    checker = _load_checker()
    _init_repo(tmp_path)
    target = tmp_path / "omnigent" / "target.py"
    target.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "reset target to alpha/beta/gamma")
    _git(tmp_path, "checkout", "-b", "feature")

    # Feature prepends one line, shifting alpha from line 1 to line 2.
    target.write_text("feature = 1\nalpha\nbeta\ngamma\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: prepend feature line")

    # Exempt commit inserts helper = 1 between feature = 1 and alpha (adjacent conflict).
    target.write_text("feature = 1\nhelper = 1\nalpha\nbeta\ngamma\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "fix: insert helper before alpha [upstream-fix]")

    if move_helper:
        target.write_text("feature = 1\nalpha\nhelper = 1\nbeta\ngamma\n", encoding="utf-8")
        _git(tmp_path, "commit", "-am", "feat: move helper after alpha")

    diffs = checker.changed_lines_by_file(tmp_path, "main")
    assert diffs["omnigent/target.py"] == expected_diff


def test_exempt_ref_excluded_across_merge_while_conflict_edits_counted(tmp_path: Path) -> None:
    checker = _load_checker()
    _init_repo(tmp_path)

    _git(tmp_path, "checkout", "-b", "exempt-i0d")
    target = tmp_path / "omnigent" / "target.py"
    base_lines = target.read_text(encoding="utf-8").splitlines()
    exempt_lines = [f"i0d_{i} = {i}" for i in range(15)] + base_lines
    target.write_text("\n".join(exempt_lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "fix(acp): orphaned requests")

    _git(tmp_path, "checkout", "-b", "feature", "main")
    feat_lines = [*base_lines, "feat_1 = 1  # acp-ext: demo", "feat_2 = 2", "feat_3 = 3"]
    target.write_text("\n".join(feat_lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "feat: add extension hook")

    _git(tmp_path, "merge", "--no-ff", "exempt-i0d", "-m", "Merge exempt-i0d into feature")
    diffs_clean = checker.changed_lines_by_file(tmp_path, "main", exempt_refs=("exempt-i0d",))
    assert diffs_clean["omnigent/target.py"] == 3

    diffs_unexempt = checker.changed_lines_by_file(tmp_path, "main")
    assert diffs_unexempt["omnigent/target.py"] == 18

    _git(tmp_path, "checkout", "-b", "feature-with-conflict", "feature~1")
    _git(tmp_path, "merge", "--no-commit", "--no-ff", "exempt-i0d")
    merged_lines = target.read_text(encoding="utf-8").splitlines()
    merged_lines.extend(["conflict_fix_1 = 1", "conflict_fix_2 = 2"])
    target.write_text("\n".join(merged_lines) + "\n", encoding="utf-8")
    _git(tmp_path, "add", "omnigent/target.py")
    _git(tmp_path, "commit", "-m", "Merge exempt-i0d with manual edits")

    diffs_conflict = checker.changed_lines_by_file(tmp_path, "main", exempt_refs=("exempt-i0d",))
    assert diffs_conflict["omnigent/target.py"] == 5


def test_stacked_and_independent_exempt_refs_on_integration_branch(tmp_path: Path) -> None:
    checker = _load_checker()
    _init_repo(tmp_path)

    _git(tmp_path, "checkout", "-b", "i0a")
    target = tmp_path / "omnigent" / "target.py"
    other = tmp_path / "omnigent" / "other.py"
    base_target = target.read_text(encoding="utf-8").splitlines()
    base_other = other.read_text(encoding="utf-8").splitlines()
    i0a_lines = [f"i0a_{i} = {i}" for i in range(4)] + base_target
    target.write_text("\n".join(i0a_lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "fix(acp): i0a")

    _git(tmp_path, "checkout", "-b", "i0d", "i0a")
    i0d_lines = i0a_lines[:4] + [f"i0d_{i} = {i}" for i in range(8)] + base_target
    target.write_text("\n".join(i0d_lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "fix(acp): i0d")

    _git(tmp_path, "checkout", "-b", "i0b", "main")
    other.write_text(
        "\n".join([f"i0b_{i} = {i}" for i in range(6)] + base_other) + "\n",
        encoding="utf-8",
    )
    _git(tmp_path, "commit", "-am", "fix(store): i0b")

    _git(tmp_path, "checkout", "-b", "feature", "i0a")
    feat_target = list(i0a_lines) + [f"feat_{i} = {i}" for i in range(5)]
    target.write_text("\n".join(feat_target) + "\n", encoding="utf-8")
    other.write_text(
        "\n".join([*base_other, "feat_other_1 = 1", "feat_other_2 = 2"]) + "\n",
        encoding="utf-8",
    )
    _git(tmp_path, "commit", "-am", "feat: hooks")
    # Put the [upstream-fix] edit in the middle of target.py so it merges cleanly with i0d.
    mid = len(i0a_lines[:4]) + 10
    upfix_target = [
        *feat_target[:mid],
        "upfix_1 = 1",
        "upfix_2 = 2",
        "upfix_3 = 3",
        *feat_target[mid:],
    ]
    target.write_text("\n".join(upfix_target) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "refactor: helper [upstream-fix]")

    _git(tmp_path, "checkout", "-b", "integration", "i0a")
    _git(tmp_path, "merge", "--no-ff", "i0b", "-m", "Merge i0b")
    _git(tmp_path, "merge", "--no-ff", "i0d", "-m", "Merge i0d")
    _git(tmp_path, "merge", "--no-ff", "feature", "-m", "Merge feature")

    diffs = checker.changed_lines_by_file(
        tmp_path,
        "main",
        head="integration",
        exempt_refs=("i0a", "i0b", "i0d"),
    )
    assert diffs["omnigent/target.py"] == 5
    assert diffs["omnigent/other.py"] == 2

    _git(tmp_path, "checkout", "-b", "integration-late", "feature")
    _git(tmp_path, "merge", "--no-ff", "i0d", "-m", "Merge i0d late")
    _git(tmp_path, "merge", "--no-ff", "i0b", "-m", "Merge i0b late")
    diffs_late = checker.changed_lines_by_file(
        tmp_path,
        "main",
        head="integration-late",
        exempt_refs=("i0a", "i0b", "i0d"),
    )
    assert diffs_late["omnigent/target.py"] == 5
    assert diffs_late["omnigent/other.py"] == 2


def test_main_enforces_budget_and_supports_head_ref(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checker = _load_checker()
    _init_repo(tmp_path)
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "INVENTORY_PATH", tmp_path / checker.INVENTORY_REL_PATH)

    _git(tmp_path, "checkout", "-b", "over-budget")
    target = tmp_path / "omnigent" / "target.py"
    base_lines = target.read_text(encoding="utf-8").splitlines()
    target.write_text(
        "\n".join(
            base_lines + ["hook = 1  # acp-ext: demo"] + [f"extra_{i} = {i}" for i in range(11)]
        )
        + "\n",
        encoding="utf-8",
    )
    _git(tmp_path, "commit", "-am", "feat: exceed budget")
    _git(tmp_path, "checkout", "main")

    rc = checker.main(["--base", "main", "--head", "over-budget", "--no-default-exempt-refs"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "omnigent/target.py: changed 12 lines > budget 10" in captured.err

    with pytest.raises(RuntimeError, match="Could not resolve --exempt-ref"):
        checker.resolve_exempt_refs(tmp_path, ["nonexistent-ref"], use_defaults=False)
