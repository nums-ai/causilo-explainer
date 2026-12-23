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


@pytest.mark.parametrize(
    "name,kind",
    [("index", "classification"), ("regression", "regression"), ("segments", "segments")],
)
def test_playground_matches_standalone_export(site, name, kind):
    demo = page(site, f"{name}.html")
    offline = page(site, f"{kind}-dashboard.html")
    payload = 'script[type="application/json"]'
    assert json.loads(demo.select_one(payload).string) == json.loads(offline.select_one(payload).string)
    if kind == "segments":
        assert demo.select_one('a[href="api-global-effects.html"].method-link')
        groups = json.loads(demo.select_one(payload).string)["globalEffects"]["groups"]
        assert [g["count"] for g in groups] == [6, 3, 3]
        assert groups[0]["pairs"][0]["name"] == "visits × tickets"
    else:
        assert demo.select_one('a[href="api-feature-response.html"].method-link')
    assert not offline.select("script[src], link[href], a[href]")
    ast.parse(demo.select_one("#python-dialog code").text)


def test_quickstart_uses_playground_predictions(site):
    quickstart = page(site, "getting-started.html")
    points = json.loads(quickstart.select_one("figure.preview")["data-points"])
    demo = json.loads(page(site, "index.html").select_one('script[type="application/json"]').string)
    visits = next(f for f in demo["features"] if f["label"] == "visits")
    assert points == visits["curve"]
    seven = next(point for point in points if point["value"] == 7)
    assert quickstart.select_one(".score strong").text == f"{seven['prediction']:.2%}"
