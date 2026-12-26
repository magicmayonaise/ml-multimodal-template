# SPDX-License-Identifier: MIT
"""Render the template and check that generated projects work.

Tests marked `e2e` install a project, then test and train it.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from itertools import combinations
from pathlib import Path

import pytest
import yaml
from copier import run_copy, run_update

ROOT = Path(__file__).resolve().parents[1]
MINIMAL = {"include_curator": False, "include_edge_deploy": False, "include_hf_sync": False}
FULL = {"include_curator": True, "include_edge_deploy": True, "include_hf_sync": True}
OPTIONAL_PATHS = {
    "include_curator": ["curation", "reports/curation"],
    "include_edge_deploy": ["deploy"],
    "include_hf_sync": ["scripts/sync_hf.py", "configs/storage/hf_hub.yaml"],
}


def clean_env() -> dict[str, str]:
    """Hide this repository's environment and git identity from the generated project."""
    identity = {"NAME": "Template Test", "EMAIL": "test@example.invalid"}
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
    for role in ("AUTHOR", "COMMITTER"):
        env |= {f"GIT_{role}_{key}": value for key, value in identity.items()}
    return env


def run(cwd: Path, *command: str, ok: bool = True) -> str:
    """Run a command and return its output. Fail if the exit status is not as expected."""
    result = subprocess.run(
        command,
        cwd=cwd,
        env=clean_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    print(f"$ {' '.join(command)}\n{result.stdout}")
    assert (result.returncode == 0) == ok, f"{' '.join(command)}\n{result.stdout}"
    return result.stdout


def train(project: Path, *overrides: str) -> str:
    return run(project, "uv", "run", "python", "scripts/train.py", *overrides)


def render(dst: Path, src: Path = ROOT, **answers: object) -> Path:
    # Without vcs_ref="HEAD", Copier renders the newest tag instead of the current code.
    run_copy(str(src), dst, data=answers, defaults=True, overwrite=True, vcs_ref="HEAD", quiet=True)
    return dst


def lint(project: Path) -> None:
    run(project, "ruff", "check", "--no-cache", ".")
    run(project, "ruff", "format", "--no-cache", "--check", ".")


def text_files(project: Path) -> list[Path]:
    return [p for p in project.rglob("*") if p.is_file() and ".git" not in p.parts]


@pytest.mark.parametrize(
    "enabled", [c for n in range(4) for c in combinations(OPTIONAL_PATHS, n)], ids="+".join
)
def test_optional_modules(tmp_path: Path, enabled: tuple[str, ...]) -> None:
    project = render(tmp_path / "p", **{name: name in enabled for name in OPTIONAL_PATHS})
    for name, paths in OPTIONAL_PATHS.items():
        for path in paths:
            assert (project / path).exists() == (name in enabled), path
    # Without the edge extra, the ONNX export test is skipped.
    for path in ("justfile", ".github/workflows/ci.yml"):
        text = (project / path).read_text(encoding="utf-8")
        syncs = [line for line in text.splitlines() if "uv sync" in line]
        assert syncs, path
        for line in syncs:
            assert ("--extra edge" in line) == ("include_edge_deploy" in enabled), line
    assert (project / ".copier-answers.yml").is_file()
    assert (project / "data" / "manifests" / ".gitkeep").is_file()
    lint(project)


@pytest.mark.parametrize(
    "answers",
    [
        {"experiment_tracker": "local", "python_version": "3.11", "license": "Apache-2.0"},
        {"experiment_tracker": "mlflow", "python_version": "3.13"},
        {"package_name": "a_very_long_package_name_for_line_limits"},
        {"project_name": "3D x", "package_name": "xy"},
    ],
    ids=["local-py311-apache", "mlflow-py313", "long-name", "short-name"],
)
def test_answers_render_valid_files(tmp_path: Path, answers: dict[str, str]) -> None:
    project = render(tmp_path / "p", **FULL, **answers)
    lint(project)
    license_id = answers.get("license", "MIT")
    title = "Apache License" if license_id == "Apache-2.0" else "MIT License"
    assert title in (project / "LICENSE").read_text(encoding="utf-8")

    for path in text_files(project):
        text = path.read_text(encoding="utf-8")
        assert "\r" not in text, path
        assert not text or (text.endswith("\n") and not text.endswith("\n\n")), path
        # GitHub Actions and just use double braces too. Nothing else may be left over.
        leftover = re.sub(r"\$\{\{.*?\}\}|\{\{ ARGS \}\}", "", text)
        assert "{{" not in leftover and "{%" not in leftover, path
        if path.suffix == ".toml":
            tomllib.loads(text)
        elif path.suffix in (".yaml", ".yml"):
            yaml.safe_load(text)
        if path.suffix in (".py", ".toml") or path.name == "justfile":
            assert text.startswith(f"# SPDX-License-Identifier: {license_id}\n"), path


def test_awkward_text_is_escaped(tmp_path: Path) -> None:
    text = 'Say "hi" & 5 < 6 \\ naïve \U0001f600'
    project = render(tmp_path / "p", description=text, author_name="Zoë O'Neil")
    metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert metadata["description"] == text
    assert metadata["authors"] == [{"name": "Zoë O'Neil"}]


@pytest.mark.parametrize(
    "answers",
    [
        {"project_slug": "foo-"},
        {"project_slug": "foo--bar"},
        {"project_slug": "Foo"},
        {"project_slug": "1foo"},
        {"package_name": "foo-bar"},
        {"package_name": "class"},
        {"package_name": "torch"},
        {"package_name": "a" * 41},
        {"project_slug": "pandera"},
    ],
    ids=lambda a: next(iter(a.values()))[:12],
)
def test_bad_names_are_rejected(tmp_path: Path, answers: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="Validation error"):
        render(tmp_path / "p", **answers)


def test_torch_index_isolation(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **FULL)
    metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    uv = metadata["tool"]["uv"]
    assert "workspace" not in uv
    assert uv["conflicts"] == [[{"extra": "cpu"}, {"extra": "cuda"}]]
    assert all(index["explicit"] and "[" not in index["url"] for index in uv["index"])
    assert not any(d.startswith("torch") for d in metadata["project"]["dependencies"])
    assert not (project / "uv.lock").exists()


def test_curation_imports_are_banned_in_the_package(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **FULL)
    source = "import nemo_curator\nimport ray\n\nprint(nemo_curator, ray)\n"
    (project / "src" / "aule_multimodal" / "bad.py").write_text(source)
    (project / "curation" / "pipelines" / "fine.py").write_text(source)
    output = run(project, "ruff", "check", "--no-cache", "--output-format=concise", ".", ok=False)
    assert output.count("TID251") == 2
    assert "fine.py" not in output


def test_update_applies_template_changes(tmp_path: Path) -> None:
    source = tmp_path / "template"
    shutil.copytree(
        ROOT, source, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", ".*_cache")
    )

    def commit(repo: Path, message: str) -> None:
        run(repo, "git", "add", "--all")
        run(repo, "git", "commit", "--quiet", "--message", message)

    run(source, "git", "init", "--quiet")
    commit(source, "v1")
    run(source, "git", "tag", "v0.0.1")

    project = render(tmp_path / "p", source, **MINIMAL)
    run(project, "git", "init", "--quiet")
    (project / "docs" / "model_card.md").write_text("# Mine\n", encoding="utf-8")
    commit(project, "project")

    with (source / "template" / "REVIEW.md.jinja").open("a", encoding="utf-8") as file:
        file.write("- [ ] New item\n")
    commit(source, "v2")
    run(source, "git", "tag", "v0.0.2")

    run_update(project, data={"include_hf_sync": True}, defaults=True, overwrite=True, quiet=True)
    assert "New item" in (project / "REVIEW.md").read_text(encoding="utf-8")
    assert (project / "docs" / "model_card.md").read_text(encoding="utf-8") == "# Mine\n"
    assert (project / "scripts" / "sync_hf.py").is_file()
    answers = yaml.safe_load((project / ".copier-answers.yml").read_text(encoding="utf-8"))
    assert answers["_commit"] == "v0.0.2"
    assert answers["include_hf_sync"] is True


def check_torch_build(project: Path) -> None:
    version = run(project, "uv", "run", "python", "-c", "import torch; print(torch.__version__)")
    if sys.platform != "darwin":
        assert "+cpu" in version


def newest_run(project: Path) -> Path:
    return max((project / "runs").rglob("provenance.json"), key=os.path.getmtime).parent


@pytest.mark.e2e
def test_minimal_project_works(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **MINIMAL)
    run(project, "just", "setup")  # also proves that setup works before `git init`
    check_torch_build(project)
    run(project, "just", "check")
    run(project, "just", "test")
    run(project, "just", "smoke")

    provenance = json.loads((newest_run(project) / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["config"]["train"]["max_steps"] == 2
    assert provenance["uv_lock_sha256"]
    assert provenance["git"] == {"commit": None, "dirty": True}  # no commit yet

    # The default tracker works without an account.
    train(project, "hardware=cpu_smoke", "tracking.enabled=true")
    assert list(newest_run(project).glob("wandb/offline-run-*"))

    # A forgotten hardware profile is an error, not a silent two-step run.
    message = run(project, "uv", "run", "python", "scripts/train.py", ok=False)
    assert "hardware" in message and "cpu_smoke" in message

    for name, shift in (("a", 0.0), ("b", 0.2)):
        rows = [{"sample_id": f"s{i}", "accuracy": (i % 7) / 10 + shift} for i in range(50)]
        lines = "\n".join(json.dumps(row) for row in rows)
        (tmp_path / f"{name}.jsonl").write_text(lines, encoding="utf-8")
    run(
        project,
        *("just", "evaluate"),
        *("--baseline-preds", (tmp_path / "a.jsonl").as_posix()),
        *("--candidate-preds", (tmp_path / "b.jsonl").as_posix()),
    )
    (report,) = (project / "reports" / "eval").glob("*.md")
    text = report.read_text(encoding="utf-8")
    assert "| Metric | Baseline | Candidate | Observed Δ | 95% CI | p-value | Significant |" in text
    assert "| accuracy | 0.2940 | 0.4940 | +0.2000 |" in text
    assert text.rstrip().endswith("| yes |")
    assert json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))["results"]

    run(project, "git", "add", "--all")
    run(project, "uv", "run", "pre-commit", "run", "--all-files")


@pytest.mark.e2e
def test_full_project_works(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **FULL, experiment_tracker="mlflow")
    run(project, "just", "setup")
    check_torch_build(project)
    run(project, "just", "check")
    assert "skipped" not in run(project, "just", "test").splitlines()[-1]

    # Curation runs in its own environment, and training accepts what it produces.
    run(project, "just", "test-curation")
    run(project, "just", "curate")
    train(project, "hardware=cpu_smoke", "tracking.enabled=true", "data=multimodal_v1")
    newest = newest_run(project)
    assert (newest / "mlflow.db").is_file()
    provenance = json.loads((newest / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["manifest"]["sha256"]

    push = "uv run python scripts/sync_hf.py push multimodal_v1 --repo-id me/data --dry-run"
    assert "would upload manifests/multimodal_v1.json" in run(project, *push.split())
