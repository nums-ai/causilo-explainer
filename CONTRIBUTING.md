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

## Publish to PyPI

Update the version in `pyproject.toml` and run `uv lock` in the release PR.
Once CI passes and the PR is merged, run [Publish to PyPI](https://github.com/nums-ai/causilo-explainer/actions/workflows/publish.yml)
on `main`. Leave **Publish** unchecked to build both distributions, check
their metadata and test the installed wheel. Review the `distributions`
artifact before running the workflow again with **Publish** checked.

The publish job uses PyPI Trusted Publishing with `publish.yml` and the
`pypi` environment. Only `main` can deploy. In a clean environment, run
`python -m pip install causilo-explainer` and `python -m pip check`.
Confirm that `python -m pip show causilo-explainer` reports the new version.

## Real model checks

Install the package with its dependencies in a separate environment.
The first fit downloads the task checkpoint. Run the examples on CPU.

```sh
python -m pip install . python-calamine rdata
python examples/real_tables.py standard
python examples/real_tables.py small
python examples/real_tables.py tall
python examples/real_tables.py wide
```

The optional `python examples/compare_estimators.py` compares one Auto MPG
query against all 128 feature subsets. Install Matplotlib for
`python examples/plot.py`. Report the SDK version, hardware and checks you ran.
For [real dataset examples](docs/real-tables.md), review the JSON under
`build/real/` before copying it to `docs/data/`. Update the matching
measurements in the guide and README.
Keep private tables, weights and rendered outputs out of Git.

[Causilo source](https://github.com/nums-ai/causilo/blob/main/LICENSE) and
[model weights](https://huggingface.co/nums-ai/causilo-1.5/blob/main/LICENSE)
have separate terms. Document any other external material and preserve
required notices.

## Preview the documentation

After the locked dev sync, run these commands from the repository root.

```sh
PYTHONPATH=src .venv/bin/python docs/build.py
.venv/bin/python -m http.server 8000 --bind 127.0.0.1 --directory build/site
```

Open http://127.0.0.1:8000/. The Pages workflow checks the build on PRs
and publishes from main. The site embeds the same template as notebook
and standalone HTML views. No checkpoints are needed for the build.

Refresh the public predictions with the real-model commands above.
Review the JSON for private values. Keep generated HTML out of Git.
Capture the Telecom conversation for the README after selecting the
feature contribution question.

The guide pages live in `docs/*.md`. To update a method page, edit
`docs/reference/<name>.md`. Keep the parameter list in signature order,
with the name and type in the first two code spans of each item. The site
reads the defaults from Python. The build checks parameter names, example
syntax, local links and fragment IDs. The quickstart and regression guide
provide setup from their first two Python blocks. The two Python blocks in
`docs/real-tables.md` provide Credit and Gasoline setup, in that order.

The site serves all assets locally. The header and favicon use the
[Nums AI mark](https://nums.world/assets/nums-mark.png) from the
[company website](https://nums.world/). The Latin variable fonts are
[Inter](https://fontsource.org/fonts/inter) and
[Geist Mono](https://fontsource.org/fonts/geist-mono) from Fontsource 5.3.2
and 5.3.1 respectively. Keep their license files alongside the assets.
