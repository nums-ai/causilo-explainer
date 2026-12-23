"""Build against the installed wheel without importing the Causilo SDK."""

import ast
import json

import pytest
from bs4 import BeautifulSoup

from docs import build


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    output = tmp_path_factory.mktemp("docs") / "site"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(build, "OUT", output)
        build.main()
    return output


def page(site, name):
    return BeautifulSoup((site / name).read_text(encoding="utf-8"), "html.parser")


@pytest.mark.parametrize("name", ["getting-started.html", "api.html", "index.html"])
def test_docs_brand(site, name):
    doc = page(site, name)
    logo = doc.select_one("header .brand img")
    assert logo["alt"] == "Nums AI"
    assert logo["src"] == doc.select_one('link[rel="icon"]')["href"] == "assets/nums-mark.png"


def test_reference_examples_and_search_targets(site):
    index = (site / "search.js").read_text(encoding="utf-8")
    entries = json.loads(index.removeprefix("const docsIndex = ").removesuffix(";\n"))
    indexed = {href: fields for href, *_, fields in entries}
    for path in (build.HERE / "reference").glob("*.md"):
        filename = f"api-{path.stem}.html"
        doc = page(site, filename)
        setup, example = doc.select_one(".recipe details code"), doc.select_one(".recipe .example code")
        ast.parse(setup.text + "\n" + example.text)
        assert doc.select_one(".recipe .output code").text
        assert indexed[filename] == [node["id"] for node in doc.select("dt[id]")]
    assert "allowed_values" in indexed["api-counterfactuals.html"]
    assert "constraints" in indexed["api-counterfactuals.html"]
    assert "max_samples" in indexed["api-global-effects.html"]
    assert "quality" in indexed["api-estimate-cost.html"]
    assert "threshold" in indexed["api-context-sensitivity.html"]
    assert "api-context-contributions.html" not in indexed
    assert "api-context-effects.html" not in indexed
    assert "prediction" in indexed["api-prediction-analysis.html"]


def test_quickstart_and_reference_use_the_playground_customer(site):
    snapshot = json.loads(build.read("data/standard.json"))["dashboard"]
    quickstart = page(site, "getting-started.html").get_text()
    for value in [snapshot["prediction"], snapshot["scenarios"][1]["prediction"]]:
        assert f"{value:.2%}" in quickstart
        assert f"{value:.2%}" in page(site, "api-what-if.html").get_text()
    assert f"{snapshot['prediction']:.2%}" in page(site, "index.html").get_text()
    for name in ("getting-started", "regression-guide"):
        ast.parse("\n".join(build.blocks(name)))


@pytest.mark.parametrize(
    "old,new", [("standard", "index"), ("regression", "small"), ("segments", "tall")]
)
def test_previous_playground_links(site, old, new):
    assert page(site, old + ".html").a["href"] == new + ".html"
    assert page(site, new + ".html").select_one("#conversation")


@pytest.mark.parametrize(
    "shape,dimensions",
    [("small", [398, 7]), ("standard", [3150, 13]), ("tall", [30000, 23]), ("wide", [60, 401])],
)
def test_real_table_snapshots(site, shape, dimensions):
    demo = page(site, "index.html" if shape == "standard" else f"{shape}.html")
    snapshot = json.loads(build.read(f"data/{shape}.json"))
    data, metrics = snapshot["dashboard"], snapshot["metrics"]
    assert metrics["shape"] == dimensions
    assert metrics["train"] + metrics["test"] == dimensions[0]
    assert metrics["prediction_calls"] > 0 and metrics["rows_scored"] > 0
    assert metrics["seconds"] > 0
    assert demo.select_one(".datasets [aria-current]").text == build.TABLES[shape][0]
    assert len(demo.select(".datasets a")) == 4
    assert demo.select_one("a[download]")["href"] == f"{shape}-dashboard.html"
    assert len(demo.select(".turn")) >= 3
    for turn in demo.select(".turn"):
        assert turn.h2.text.endswith("?")
        source = turn.select_one("details pre code").text
        assert f'load_case("{shape}")' in source
        ast.parse(source)
    offline = page(site, f"{shape}-dashboard.html")
    assert json.loads(offline.select_one('script[type="application/json"]').string) == data
    assert not offline.select("script[src], link[href], a[href]")
    assert len(demo.select(".sweep")) == sum(bool(f["curve"]) for f in data["features"])
    assert len(data["originals"]) == metrics["explained"]
    if shape == "tall":
        groups = data["globalEffects"]["groups"]
        assert groups[0]["count"] == sum(g["count"] for g in groups[1:]) == 16
        assert all(len(g["features"]) == dimensions[1] for g in groups)
        assert not data["rowLabels"]
        return
    features = data["features"]
    assert len(features) == dimensions[1]
    assert data["baseline"] + sum(f["contribution"] for f in features) == pytest.approx(
        data["prediction"]
    )
    if shape == "small":
        assert data["search"]["candidates"][0]["prediction"] == pytest.approx(16.638, abs=0.001)
        assert data["contextCoverage"]["checked"] == metrics["subset_fits"] == 12
    elif shape == "standard":
        assert len(data["scenarios"]) == 2
        assert {f["label"] for f in features if f["current"] != "withheld"} == {
            "Call Failure",
            "Tariff Plan",
        }
    else:
        assert sum(bool(f["curve"]) for f in features) == 3
        assert all(f["current"] == "withheld" for f in features if not f["curve"])
