# Contributing to Causilo Explainer

Start from `main` and open a focused PR. Include a short example of the
user question and the expected output. Cover changes with a regression
test and update the [analysis guide](docs/prediction-analysis.md).

## Offline checks

Run from the repository root with Python 3.10 or 3.13 and uv. The test
environment installs only development dependencies. Tests use analytic
fixtures and Causilo estimator doubles without downloading weights.

```sh
uv sync --locked --only-group dev
source .venv/bin/activate
ruff check
ruff format --check
mypy
uv build --wheel
uv pip install --no-deps --reinstall dist/causilo_explainer-*.whl
python -m pytest -q
```

## Real model checks

Install the package with its dependencies in a separate environment.
The first fit downloads the task checkpoint. Run the examples on CPU.

```sh
python -m pip install .
python examples/classification.py
python examples/regression.py
```

For the optional PNG, install Matplotlib and run `python examples/plot.py`.
Report the SDK version, hardware and checks you ran. Use synthetic data.
Keep private tables, weights and rendered outputs out of Git.

[Causilo source](https://github.com/nums-ai/causilo/blob/main/LICENSE) and
[model weights](https://huggingface.co/nums-ai/causilo-1.5/blob/main/LICENSE)
have separate terms. Document any other external material and preserve
required notices.
