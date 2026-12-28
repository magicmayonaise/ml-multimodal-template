# ml-multimodal-template

A [Copier](https://copier.readthedocs.io) template for ML projects that are reproducible from the first commit. It is not tied to a domain or dataset. It runs on macOS (Apple Silicon), Linux and WSL2 (CPU or NVIDIA), Windows and GitHub Actions.

[![Template CI](https://github.com/magicmayonaise/ml-multimodal-template/actions/workflows/template-ci.yml/badge.svg)](https://github.com/magicmayonaise/ml-multimodal-template/actions/workflows/template-ci.yml)

## Create a project

You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems) (`uv tool install rust-just`).

```bash
uvx copier copy gh:magicmayonaise/ml-multimodal-template my-project
cd my-project
just setup       # or `just setup-gpu` for an NVIDIA GPU
just ci          # check, test, and train two small models
```

## What you get

- A small working multimodal model that handles missing modalities, with a training loop that supports fp16, bf16 and gradient accumulation.
- PyTorch from exclusive `cpu` and `cuda` extras, so CI never downloads CUDA wheels.
- A paired significance test that treats the person, document or video as the independent unit, not the single row. It says so when a result rests on few or skewed groups.
- Data contracts: checksummed manifests, a license check, and leakage checks by ID, group and content.
- A [workflow guide](template/docs/workflow.md.jinja) with step-by-step scenarios: a first dataset, a fair comparison, a leaked key, a red CI.
- A held-out test split that is scored once, and comparisons over several training seeds.
- A trivial baseline, and one command that trains it and the model and compares them.
- Bit-exact reproducibility tests on the CPU, exact resume from a checkpoint, and a `provenance.json` for every run.
- Configuration that is validated before a run starts, so a misspelled option is an error.
- Ruff, basedpyright, import-linter, pre-commit, gitleaks, property-based tests and an overfit-one-batch test.

## Options

| Question | Default | Effect |
| --- | --- | --- |
| `python_version` | `3.12` | Minimum Python: 3.11, 3.12 or 3.13 |
| `license` | `MIT` | MIT or Apache-2.0 |
| `experiment_tracker` | `wandb` | `local`, `wandb` (offline by default) or `mlflow` |
| `include_curator` | no | Adds `curation/`, a separate project for NVIDIA NeMo Curator |
| `include_edge_deploy` | no | Adds `deploy/` and tested ONNX export |
| `include_hf_sync` | yes | Adds data sync with the Hugging Face Hub |

The curation pipeline is a working stub on synthetic records. It shows the data contract from curation to training; you add the NeMo Curator stages.

## Update a project

> **From a version without `group_id`:** shards and manifests now use schema version 2. Add a `group_id` column to your shards, set `schema_version` to 2 and add `data/manifests/licenses.yaml`. In your own configs, replace `deterministic: true` with `determinism: strict`.

> **If you have your own synthetic data config:** add `seed: 42` to it. The data no longer follows the training seed.

> Switching an option off deletes its files, including your edits to them.

Commit your work, then run this in the project to get template changes or to switch an option on or off:

```bash
uvx copier update
```

## Work on the template

```bash
uv sync
uv run ruff check .
uv run pytest -m "not e2e"   # seconds: renders projects and lints them
uv run pytest                # minutes: also installs, tests and trains them
```

Files in `template/` that end in `.jinja` are rendered. Wrap literal double braces, such as those in GitHub Actions or just, in `{% raw %}` and `{% endraw %}`.

To release, tag a commit and push the tag. `copier copy` and `copier update` use the newest tag.

## License

[MIT](LICENSE). Generated projects use the license you choose.
