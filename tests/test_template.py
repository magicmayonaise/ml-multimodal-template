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
    return run(project, "uv", "run", "--no-sync", "python", "scripts/train.py", *overrides)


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
        leftover = re.sub(r"\$\{\{.*?\}\}|\{\{ ARGS \}\}|\{\{ if path_exists.*\}\}", "", text)
        assert "{{" not in leftover and "{%" not in leftover, path
        if path.suffix == ".toml":
            tomllib.loads(text)
        elif path.suffix in (".yaml", ".yml"):
            yaml.safe_load(text)
        if path.suffix in (".py", ".toml") or path.name == "justfile":
            assert text.startswith(f"# SPDX-License-Identifier: {license_id}\n"), path


def test_projects_start_neutral(tmp_path: Path) -> None:
    """The template serves every kind of project, so no example may come from one of them."""
    project = render(tmp_path / "p", **FULL)
    words = re.compile(r"\b(aule|fly|flies|drosophila|connectome|animals?|mice|helia)\b", re.I)
    found = [
        f"{path.relative_to(project)}: {match.group()}"
        for path in text_files(project)
        if (match := words.search(path.read_text(encoding="utf-8")))
    ]
    assert not found


@pytest.mark.parametrize("answers", [MINIMAL, FULL], ids=["minimal", "full"])
def test_workflow_guide_matches_the_project(tmp_path: Path, answers: dict[str, bool]) -> None:
    """A guide that names a missing command, file or option is worse than none."""
    project = render(tmp_path / "p", **answers)
    guide = (project / "docs" / "workflow.md").read_text(encoding="utf-8")
    card = (project / "docs" / "daily-card.md").read_text(encoding="utf-8")
    justfile = (project / "justfile").read_text(encoding="utf-8")

    recipes = set(re.findall(r"^([a-z][a-z-]*)(?: \*ARGS)?:", justfile, re.M))
    used = set(re.findall(r"(?:^|`)just ([a-z][a-z-]*)", guide, re.M))
    assert {"ci", "evaluate", "predict"} <= used <= recipes
    on_card = set(re.findall(r"`just ([a-z][a-z-]*)", card))
    assert {"ci", "evaluate"} <= on_card <= recipes

    # The guide and its one-page version have to name the same steps in the same order.
    loop = re.findall(r"^\d\. \*\*([A-Z][a-z]+)", guide.split("## Core research loop")[0], re.M)
    assert re.findall(r"^\| \d ([A-Z][a-z]+)", card, re.M) == loop
    assert len(loop) == 8

    paths = re.findall(r"`([\w.-]+/[\w./-]*|[\w-]+\.(?:md|toml|lock))`", guide)
    made_later = {".hydra/overrides.yaml", "uv.lock", "deploy/model.onnx", "scripts/export_onnx.py"}
    made_later |= {"configs/data/my_dataset.yaml"}
    assert len(paths) > 20
    assert not [p for p in paths if p not in made_later and not (project / p).exists()]

    choices = re.findall(r"\b(hardware|experiment|data|model|storage)=(\w+)", guide)
    choices = [choice for choice in choices if choice != ("data", "my_dataset")]
    assert not [c for c in choices if not (project / "configs" / c[0] / f"{c[1]}.yaml").is_file()]

    # A pattern that finds runs has to use a label that some command in the guide creates.
    experiments = [p.stem for p in (project / "configs" / "experiment").glob("*.yaml")]
    labels = {re.sub(r"^exp_(\d+)_", r"exp\1-", name).replace("_", "-") for name in experiments}
    labels |= set(re.findall(r"\bname=([a-z0-9-]+)", guide))
    searched = set(re.findall(r"runs/\*_([^_]+)_\*", guide))
    assert searched
    assert searched <= labels

    headings = {
        re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
        for h in re.findall(r"^#+ (.+)", guide, re.M)
    }
    links = set(re.findall(r"\]\(#([^)]+)\)", guide))
    assert links <= headings
    scenarios = re.findall(r"^### (.+)", guide, re.M)
    assert all(f"[{title}](#" in guide for title in scenarios)


def test_commands_in_documents_can_be_pasted(tmp_path: Path) -> None:
    """Bash reads `data=<name>` as a redirection, so commands need a real example."""
    project = render(tmp_path / "p", **FULL)
    documents = [ROOT / "README.md", *(p for p in text_files(project) if p.suffix == ".md")]
    blocks = [
        (path.name, block)
        for path in documents
        for block in re.findall(r"```bash\n(.*?)```", path.read_text(encoding="utf-8"), re.S)
    ]
    assert len(blocks) > 20
    assert not [
        (name, line)
        for name, block in blocks
        for line in block.splitlines()
        if re.search(r"(?<!<)<\w", line)
    ]


def test_documents_keep_your_data_apart_from_the_example(tmp_path: Path) -> None:
    """The entry of `multimodal_v1` allows training, so your own data needs its own name."""
    project = render(tmp_path / "p", **FULL)
    example = re.compile(r"data=multimodal_v1|sync_hf\.py (?:push|pull) multimodal_v1")
    documents = [path for path in text_files(project) if path.suffix == ".md"]
    assert not [
        (path.name, line)
        for path in documents
        for line in path.read_text(encoding="utf-8").splitlines()
        if example.search(line)
    ]
    guide = (project / "docs" / "workflow.md").read_text(encoding="utf-8")
    assert "to `configs/data/my_dataset.yaml`" in guide


def test_no_document_types_a_run_folder(tmp_path: Path) -> None:
    """Training refuses hydra.run and hydra.sweep, so no guide may tell anyone to use them."""
    project = render(tmp_path / "p", **FULL)
    old = re.compile(r"hydra\.(run|sweep)\.\w+=|runs/<date>|runs/sweeps|runs/multirun")
    documents = [path for path in text_files(project) if path.suffix == ".md"]
    assert len(documents) > 10
    assert not [path.name for path in documents if old.search(path.read_text(encoding="utf-8"))]


def test_no_document_shows_a_run_that_training_refuses(tmp_path: Path) -> None:
    """Every command names a page that the same document starts, or is a two-step trial."""
    project = render(tmp_path / "p", **FULL)
    commands = 0
    for name in ("README.md", "docs/workflow.md"):
        text = (project / name).read_text(encoding="utf-8").replace("\\\n", " ")
        started = set(re.findall(r"just logbook new ([a-z0-9-]+)", text))
        for command in re.findall(r"^uv run python scripts/train\.py .+$", text, re.M):
            commands += 1
            pages = re.findall(r" page=([a-z0-9-]+)", command)
            assert pages or "hardware=cpu_smoke" in command, command
            assert started.issuperset(pages), command
    assert commands > 5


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
    extras = metadata["project"]["optional-dependencies"]
    assert extras["cpu"] == extras["cuda"]
    assert "<" in extras["cpu"][0], "without a cap, a dead index lags behind silently"
    assert uv["sources"]["torch"] == uv["sources"]["torchvision"]
    assert not (project / "uv.lock").exists()


def test_curation_imports_are_banned_in_the_package(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **FULL)
    source = "import nemo_curator\nimport ray\n\nprint(nemo_curator, ray)\n"
    (project / "src" / "my_ml_project" / "bad.py").write_text(source)
    (project / "curation" / "pipelines" / "fine.py").write_text(source)
    output = run(project, "ruff", "check", "--no-cache", "--output-format=concise", ".", ok=False)
    assert output.count("TID251") == 2
    assert "fine.py" not in output


def test_only_the_package_needs_types(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **MINIMAL)
    source = "def area(width, height):\n    return width * height\n"
    (project / "src" / "my_ml_project" / "area.py").write_text(source)
    (project / "tests" / "area.py").write_text(source)
    cell = {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None}
    cells = [cell | {"id": "a", "source": source.rstrip()}]
    notebook = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    (project / "notebooks" / "look.ipynb").write_text(json.dumps(notebook))
    output = run(project, "ruff", "check", "--no-cache", "--output-format=concise", ".", ok=False)
    assert output.count("ANN001") == 2
    assert "notebooks" not in output and "tests" not in output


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


def check_one_torch_version(project: Path) -> None:
    """CPU, CUDA and macOS must run the same release, or results stop being comparable."""
    lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
    versions = {p["version"].split("+")[0] for p in lock["package"] if p["name"] == "torch"}
    assert len(versions) == 1, versions


def check_that_gates_can_fail(project: Path) -> None:
    """Plant one mistake at a time. Each has to fail for its own reason, and only then."""
    package = project / "src" / "my_ml_project"
    tests = ("uv", "run", "--no-sync", "pytest", "-q", "tests/test_architecture.py")
    layers = ("uv", "run", "--no-sync", "lint-imports", "--no-logo")
    types = ("uv", "run", "--no-sync", "ty", "check")
    upward = "\nfrom my_ml_project.training import losses  # noqa: E402, F401\n"
    mistakes = [
        (package / "models" / "system.py", upward, layers, "not allowed to import"),
        (package / "extra.py", "", layers, "extra"),
        (package / "utils" / "hashing.py", '\nCOUNT: int = "one"\n', types, "invalid-assignment"),
        (project / "configs/hardware/mps.yaml", "\nspeling: 1\n", tests, "speling"),
        (project / "TASK-stray.md", "x\n", tests, "TASK-stray.md"),
    ]
    run(project, *tests)
    run(project, *layers)
    run(project, *types)
    for path, text, command, reason in mistakes:
        original = path.read_text(encoding="utf-8") if path.exists() else None
        path.write_text((original or "") + text, encoding="utf-8")
        assert reason in run(project, *command, ok=False)
        path.write_text(original, encoding="utf-8") if original is not None else path.unlink()


def check_torch_build(project: Path) -> None:
    version = run(
        project, "uv", "run", "--no-sync", "python", "-c", "import torch; print(torch.__version__)"
    )
    if sys.platform != "darwin":
        assert "+cpu" in version


def platform_name() -> str:
    """Return what generated projects call this machine in the name of a run."""
    return os.environ.get("RUN_PLATFORM") or ("ci" if os.environ.get("CI") else "local")


def newest_run(project: Path) -> Path:
    return max((project / "runs").rglob("provenance.json"), key=os.path.getmtime).parent


def start_page(project: Path, label: str) -> Path:
    """Start a logbook page and write its question and prediction."""
    run(project, "just", "logbook", "new", label)
    (page,) = (project / "reports" / "logbook").glob(f"*_{label}.md")
    text = page.read_text(encoding="utf-8")
    for name in ("Question", "Prediction"):
        text = text.replace(f"## {name}\n", f"## {name}\n\nThe model wins.\n")
    page.write_text(text, encoding="utf-8")
    return page


@pytest.mark.e2e
def test_minimal_project_works(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **MINIMAL)
    run(project, "just", "setup")  # also proves that setup works before `git init`
    check_torch_build(project)
    check_one_torch_version(project)
    run(project, "just", "ci")  # check, test and smoke, exactly as in the generated CI
    check_that_gates_can_fail(project)

    # The smoke run compares the model with the trivial baseline.
    smoke = (project / "runs" / "smoke" / "report.md").read_text(encoding="utf-8")
    assert "Samples: 64, in 16 independent groups" in smoke
    assert "macro_f1" in smoke

    # CI refuses a lockfile that does not match pyproject.toml.
    pyproject = project / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    pyproject.write_text(text.replace('"scipy>=1.14"', '"scipy>=1.15"'), encoding="utf-8")
    assert "lockfile" in run(project, "uv", "sync", "--locked", "--extra", "cpu", ok=False)
    pyproject.write_text(text, encoding="utf-8")

    provenance = json.loads((newest_run(project) / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["config"]["train"]["max_steps"] == 2
    assert provenance["uv_lock_sha256"]
    assert provenance["git"] == {"commit": None, "dirty": True}  # no commit yet

    # The default tracker works without an account.
    train(project, "hardware=cpu_smoke", "tracking.enabled=true")
    newest = newest_run(project)
    assert list(newest.glob("wandb/offline-run-*"))

    # An interrupted run continues from its checkpoint.
    # It trains for longer than a trial, so it needs a page with a committed prediction.
    resume = f"resume={(newest / 'checkpoint.pt').relative_to(project).as_posix()}"
    profile = ("hardware=mps", "hardware.device=cpu", "hardware.batch_size=8")
    longer = (*profile, "train.max_steps=4", "tracking.mode=offline", resume)
    refused = ("uv", "run", "--no-sync", "python", "scripts/train.py", *longer)
    before = sorted((project / "runs").iterdir())
    assert "needs a logbook page" in run(project, *refused, ok=False)
    start_page(project, "longer")
    assert "commit the question" in run(project, *refused, "page=longer", ok=False)
    assert sorted((project / "runs").iterdir()) == before
    run(project, "git", "add", "--all")
    run(project, "git", "commit", "--quiet", "--no-verify", "--message", "Predict the result")
    assert "steps: 4" in train(project, *longer, "page=longer")

    # A forgotten hardware profile is an error, not a silent two-step run.
    message = run(project, "uv", "run", "--no-sync", "python", "scripts/train.py", ok=False)
    assert "hardware" in message and "cpu_smoke" in message

    # Two methods over several seeds, on data that no choice was based on. The prediction
    # comes first, and it is committed, so that no run is marked as dirty.
    page = start_page(project, "trivial-vs-mean")
    run(project, "git", "add", "--all")
    run(project, "git", "commit", "--quiet", "--no-verify", "--message", "Predict the result")

    # One label is given, and the other comes from the experiment.
    offline = ("tracking.enabled=true", "tracking.mode=offline")
    methods = {
        "exp000-trivial": ("experiment=exp_000_trivial",),
        "fusion-mean": ("experiment=exp_001_baseline", "name=fusion-mean"),
    }
    for label, choice in methods.items():
        sweep = ("seed=1,2,3,4,5", "hardware=cpu_smoke", "page=trivial-vs-mean", *offline)
        train(project, "-m", *sweep, *choice)
        folders = sorted((project / "runs").glob(f"*_{label}_*/"))
        ends = [re.sub(r"^[\d-]+_", "", folder.name) for folder in folders]
        commit = run(project, "git", "rev-parse", "HEAD")[:7]
        assert sorted(ends) == [
            f"{label}_{platform_name()}_s{seed}_{commit}_j{seed - 1}" for seed in range(1, 6)
        ]
        for folder in folders:
            run_dir = folder.relative_to(project).as_posix()
            run(project, "just", "predict", "--run", run_dir, "--split", "test")
    trivial, mean = (f"runs/*_{label}_*" for label in methods)
    report = run(
        project,
        *("just", "evaluate", "--group-col", "group_id"),
        *("--baseline-preds", f"{trivial}/predictions_test.jsonl"),
        *("--candidate-preds", f"{mean}/predictions_test.jsonl"),
    )
    assert "Samples: 64, in 16 independent groups" in report
    assert "Seeds: 1, 2, 3, 4, 5" in report
    assert "uncommitted code" not in report
    assert "- Candidate: `fusion-mean-" in report
    (saved,) = (project / "reports" / "eval").glob("*_exp000-trivial-vs-fusion-mean.md")
    saved.unlink()
    saved.with_suffix(".json").unlink()
    assert "Added 10 run(s)" in run(
        project, "just", "logbook", "add", "trivial-vs-mean", trivial, mean
    )
    assert "next: write the result" in run(project, "just", "logbook")
    run(project, "just", "layout")

    for name, shift in (("a", 0.0), ("b", 0.2)):
        rows = [
            {"sample_id": f"s{i}", "group_id": f"g{i // 2}", "accuracy": (i % 7) / 10 + shift}
            for i in range(80)
        ]
        lines = "\n".join(json.dumps(row) for row in rows)
        (tmp_path / f"{name}.jsonl").write_text(lines, encoding="utf-8")
    run(
        project,
        *("just", "evaluate", "--group-col", "group_id"),
        *("--baseline-preds", (tmp_path / "a.jsonl").as_posix()),
        *("--candidate-preds", (tmp_path / "b.jsonl").as_posix()),
    )
    (report,) = (project / "reports" / "eval").glob("*.md")
    text = report.read_text(encoding="utf-8")
    assert "| 95% CI | p-value | Adjusted p | Significant |" in text
    assert "Samples: 80, in 40 independent groups" in text
    (row,) = [line for line in text.splitlines() if line.startswith("| accuracy |")]
    assert "| +0.2000 |" in row
    assert row.endswith("| yes |")
    assert json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))["results"]

    run(project, "git", "add", "--all")
    run(project, "uv", "run", "--no-sync", "pre-commit", "run", "--all-files")

    # A commit with a page that skips a step is refused, and so is the next one after it.
    text = page.read_text(encoding="utf-8")
    page.write_text(text.replace("## Decision\n", "## Decision\n\nKeep it.\n"), encoding="utf-8")
    commit = ("git", "commit", "--quiet", "--message", "Decide")
    run(project, "git", "add", "--all")
    assert "a decision, but no result" in run(project, *commit, ok=False)
    run(project, "git", "commit", "--quiet", "--no-verify", "--message", "Skip the hooks")
    (project / "docs" / "note.md").write_text("Something else\n", encoding="utf-8")
    run(project, "git", "add", "--all")
    assert "a decision, but no result" in run(project, *commit, ok=False)
    page.write_text(text, encoding="utf-8")
    run(project, "git", "add", "--all")
    run(project, *commit)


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

    # The curation tests still pass with a real dataset, although CI does not have its raw data.
    pipeline = project / "curation" / "pipelines" / "run.py"
    settings = project / "curation" / "configs" / "base_ray.yaml"
    originals = {path: path.read_text(encoding="utf-8") for path in (pipeline, settings)}
    stub = "return synthetic_records(cfg)"
    no_data = originals[pipeline].replace(stub, "raise FileNotFoundError")
    renamed = originals[settings].replace("name: multimodal_v1", "name: my_dataset")
    assert no_data != originals[pipeline] and renamed != originals[settings]
    pipeline.write_text(no_data, encoding="utf-8")
    settings.write_text(renamed, encoding="utf-8")
    run(project, "just", "test-curation")
    for path, original in originals.items():
        path.write_text(original, encoding="utf-8")

    training = ("hardware=cpu_smoke", "tracking.enabled=true", "data=multimodal_v1")
    train(project, *training)
    newest = newest_run(project)
    assert (newest / "mlflow.db").is_file()
    provenance = json.loads((newest / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["manifest"]["sha256"]

    # Data without a license that allows training stops the run.
    registry = project / "data" / "manifests" / "licenses.yaml"
    text = registry.read_text(encoding="utf-8")
    denied = text.replace("training_allowed: true", "training_allowed: false")
    registry.write_text(denied, encoding="utf-8")
    script = ("uv", "run", "--no-sync", "python", "scripts/train.py", *training)
    assert "may not be used for training" in run(project, *script, ok=False)
    registry.write_text(text, encoding="utf-8")

    push = (
        "uv run --no-sync python scripts/sync_hf.py push multimodal_v1 --repo-id me/data --dry-run"
    )
    assert "would upload manifests/multimodal_v1.json" in run(project, *push.split())
