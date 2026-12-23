"""Build the offline documentation, API reference and precomputed playgrounds."""

import ast
import hashlib
import inspect
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

import markdown
from bs4 import BeautifulSoup
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

import causilo_explainer as cx

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "build" / "site"
REPO = "https://github.com/nums-ai/causilo-explainer"
TEMPLATES = Environment(
    loader=FileSystemLoader(HERE / "templates"),
    autoescape=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)
GUIDES = {
    "Get started": [
        ("getting-started", "Quickstart", "bolt"),
        ("regression-guide", "Regression", "trend"),
        ("real-tables", "Real datasets", "table"),
    ],
    "Prediction analysis": [
        ("prediction-analysis#choose-the-fit", "Use your own model", "box"),
        ("prediction-analysis#select-a-score", "Select a score", "focus"),
        ("prediction-analysis#compare-groups", "Compare groups", "bars"),
        ("prediction-analysis#explore-an-input", "Explore an input", "curve"),
        ("prediction-analysis#compare-specific-changes", "What-if scenarios", "split"),
        ("prediction-analysis#search-for-a-target", "Find a target", "target"),
        ("prediction-analysis#check-context-sensitivity", "Context sensitivity", "rows"),
        ("prediction-analysis#use-the-result", "Read results", "table"),
        ("prediction-analysis#share-a-snapshot", "Share a snapshot", "share"),
    ],
    "Resources": [
        ("feature-shapley", "Shapley attribution", "bars"),
        ("troubleshooting", "Troubleshooting", "help"),
    ],
}
# Ordered groups define the sidebar. Signatures and defaults come from the SDK.
API = {
    "Getting started": ["Explainer", "analyze", "PredictionAnalysis", "row"],
    "Input features": [
        "feature_effects",
        "global_effects",
        "distribution",
        "feature_response",
        "what_if",
        "counterfactuals",
        "FeatureShapley",
    ],
    "Training context": ["context_sensitivity"],
    "Results & usage": ["to_dataframe", "to_dict", "to_json", "estimate_cost", "usage"],
    "Visualization": ["dashboard", "plot", "to_html", "save_html"],
}
DEMO = {
    "index": ("classification", "Customer churn", "3 visits and 4 support tickets"),
    "regression": ("regression", "Daily rentals", "24°C with rain on Tuesday"),
    "segments": ("segments", "Customer groups", "Six customers with different visit counts"),
}
TABLES = {
    "small": (
        "Auto MPG",
        "How much can one training car move the fuel economy prediction? Select a row to remove it.",
    ),
    "standard": (
        "Telecom churn",
        "Compare the same customer on two tariff plans. Then vary the number of failed calls.",
    ),
    "tall": (
        "Credit default",
        "Switch between repayment groups to compare the features behind their default scores.",
    ),
    "wide": (
        "Gasoline spectra",
        "Explore the three largest contributions to predicted octane. Change one wavelength reading at a time.",
    ),
}
PLAYGROUND_METHODS = {
    "feature_effects",
    "feature_response",
    "context_sensitivity",
    "what_if",
    "counterfactuals",
}
SECTIONS = {"Guides": "getting-started", "API reference": "api", "Playground": "index"}


def slug(name):
    return re.sub(r"(?<!^)([A-Z])", r"-\1", name).lower().replace("_", "-")


def url(page):
    path, sep, anchor = page.partition("#")
    return path + ".html" + sep + anchor


def read(path):
    return (HERE / path).read_text(encoding="utf-8")


def render(template, **context):
    return Markup(TEMPLATES.get_template(template + ".html").render(**context))


def code(source, language="python", signature=False):
    if language == "python" and not signature:
        ast.parse(source)
    return Markup(highlight(source, get_lexer_by_name(language), HtmlFormatter(nowrap=True)).rstrip())


def blocks(page):
    return re.findall(r"```python\n(.*?)\n```", read(page + ".md"), re.S)


def setup(name):
    fit, predict, *_ = blocks("getting-started")
    if name == "Explainer":
        return fit
    if name in {"analyze", "FeatureShapley", "row"}:
        return fit + "\n" + predict.splitlines()[0]
    return fit + "\n" + predict.rsplit("\n", 1)[0]


def article(path):
    html = markdown.markdown(read(path), extensions=["fenced_code", "tables", "toc"])
    body = BeautifulSoup(html, "html.parser")
    for link in body.select("a[href]"):
        href = link["href"].removeprefix("https://nums-ai.github.io/causilo-explainer/")
        dest = urlsplit(href)
        if not dest.scheme and dest.path.endswith(".md"):
            source = (HERE / path).parent / dest.path
            name = source.stem
            if source.parent.resolve() == HERE / "reference":
                name = "api-" + name
            href = href.replace(dest.path, url(name), 1)
        link["href"] = href
    for table in body.select("table"):
        table.wrap(body.new_tag("div", attrs={"class": "doc-table", "tabindex": "0"}))
    return body


def heading_link(body, heading):
    link = body.new_tag(
        "a",
        href="#" + heading["id"],
        attrs={"class": "anchor", "aria-label": "Link to " + heading.get_text()},
    )
    link.string = "#"
    heading.append(link)


def guide(page, data):
    path = f"{page}.md"
    body = article(path)
    title = body.h1.extract().text
    lead = body.p.extract()
    headings = [(h["id"], h.text) for h in body.select("h2")]
    for h in body.select("h2, h3"):
        heading_link(body, h)
    for pre in body.select("pre"):
        language = pre.code["class"][0].removeprefix("language-")
        snippet = pre.code.get_text().rstrip()
        choices = [(language, snippet)]
        if language == "sh":
            choices = [("pip", snippet), ("uv", snippet.replace("python -m pip", "uv pip"))]
        box = render("code", choices=choices)
        pre.replace_with(BeautifulSoup(box, "html.parser"))
    sample = ""
    if page in {"getting-started", "regression-guide"}:
        sample = "\n\n".join(blocks(page)) + "\n"
        ast.parse(sample)
    return dict(
        title=title,
        lead=Markup(lead.decode_contents()),
        toc=headings,
        path=path,
        body=Markup(str(body)),
        sample=sample,
        points=next(f["curve"] for f in data["features"] if f["label"] == "visits"),
    )


def method(name):
    """Pair documented parameters with the actual callable and reject drift."""
    path = f"reference/{slug(name)}.md"
    body = article(path)
    title = body.h1.extract().text
    assert title == (name if name[0].isupper() else name + "()")
    lead = body.p.extract()
    example = body.find(id="example").extract()
    assert example.text == "Example"
    source, output = [pre.extract().get_text().rstrip() for pre in body.select("pre")]
    preamble = setup(name)
    ast.parse(preamble + "\n" + source)
    if name[0].isupper():
        obj, prefix = getattr(cx, name), ""
    elif name == "analyze":
        obj, prefix = cx.Explainer.analyze, "explainer."
    elif name == "distribution":
        obj, prefix = cx.GlobalEffects.distribution, "result."
    elif name in {"plot", "to_dataframe"}:
        obj, prefix = getattr(cx.FeatureEffects, name), "result."
    elif name in {"to_html", "save_html"}:
        obj, prefix = getattr(cx.PredictionDashboard, name), "view."
    else:
        obj, prefix = getattr(cx.PredictionAnalysis, name), "analysis."
    props = name == "PredictionAnalysis"
    fields = {}
    fields_title = "Properties" if props else "Parameters"
    group = body.find(id=fields_title.lower())
    if group:
        listing = group.find_next_sibling("ul").extract()
        group.extract()
        for item in listing.select("li"):
            field, kind = [el.extract().text for el in item.select("code")[:2]]
            fields[field] = dict(kind=kind, text=Markup(item.decode_contents().strip()))
    if props:
        assert set(fields) == {
            key
            for key, val in inspect.getmembers(obj)
            if isinstance(val, property) and not key.startswith("_")
        }
        signature = ""
    else:
        params = [p for p in inspect.signature(obj).parameters.values() if p.name != "self"]
        assert [p.name for p in params] == list(fields), (
            f"Update {path} for {name}{inspect.signature(obj)}"
        )
        parts = []
        for p in params:
            if p.kind == p.KEYWORD_ONLY and "*" not in parts:
                parts.append("*")
            default = None if p.default is p.empty else repr(p.default)
            fields[p.name]["default"] = default
            parts.append(p.name if default is None else f"{p.name}={default}")
        args = ", ".join(parts)
        if len(args) + len(prefix + name) > 58:
            args = "\n    " + ",\n    ".join(parts) + ",\n"
        signature = f"{prefix}{name}({args})"
    for h in body.select("h2"):
        heading_link(body, h)
    return dict(
        title=title,
        path=path,
        lead=Markup(lead.decode_contents()),
        fields=fields,
        fields_title=fields_title,
        signature=signature,
        example=source,
        output=output,
        setup=preamble,
        body=Markup(str(body)),
        playground=url("segments") + "#global-effects"
        if name in {"global_effects", "distribution"}
        else url("index") + ("#" + slug(name) if name in PLAYGROUND_METHODS else ""),
    )


def demo(kind, title, detail, data):
    view = cx.PredictionDashboard(data, None)
    view.save_html(OUT / f"{kind}-dashboard.html")
    if kind in TABLES:
        source = read("../examples/real_tables.py")
    else:
        source = read(f"data/{kind}.py.txt")
    if kind == "classification":
        source = setup("dashboard") + "\n\n" + source
    elif kind == "segments":
        source = blocks("getting-started")[0] + "\n\n" + source
    elif kind == "regression":
        source = blocks("regression-guide")[0] + "\n" + source
    ast.parse(source)
    # Keep links in the hosted demo only. Saved dashboards have no site dependencies.
    body = BeautifulSoup(view.to_html(fragment=True), "html.parser")
    for heading in body.select("[data-method]"):
        method = heading["data-method"]
        heading["id"] = slug(method)
        link = body.new_tag(
            "a",
            href=url("api-" + slug(method)),
            attrs={
                "class": "method-link",
                "aria-label": f"Read the {method}() reference",
                "title": f"{method}() reference",
            },
        )
        link.append(
            BeautifulSoup(
                '<svg class="icon" aria-hidden="true"><use href="#i-code"></use></svg>', "html.parser"
            )
        )
        heading.append(link)
    return dict(title=title, kind=kind, detail=detail, example=source, body=Markup(str(body)))


def validate(pages):
    """Check links after rendering, including fragment IDs in other documents."""
    links, destinations = [], {}
    for page in pages:
        file = url(page)
        body = BeautifulSoup((OUT / file).read_text(encoding="utf-8"), "html.parser")
        ids = [el["id"] for el in body.select("[id]")]
        assert len(ids) == len(set(ids)), f"Duplicate IDs in {file}"
        destinations[file] = set(ids)
        for node in body.select("[href], [src]"):
            target = urlsplit(node.get("href", node.get("src")))
            if not target.scheme:
                links.append((file, target.path or file, target.fragment))
    for origin, file, anchor in links:
        assert (OUT / file).is_file(), f"{origin} links to missing {file}"
        if anchor:
            assert anchor in destinations[file], f"{origin} links to missing {file}#{anchor}"


def write_search_index(pages):
    index = []
    for page, (template, section, group, entry) in pages.items():
        text = BeautifulSoup(str(entry["body"]), "html.parser")
        intro = BeautifulSoup(str(entry.get("lead", "")), "html.parser").get_text()
        if template == "demo":
            intro = group + " · " + entry["detail"]
        words = " ".join(text.stripped_strings) if template != "demo" else ""
        index.append([url(page), section, entry["title"], intro, words, list(entry.get("fields", {}))])
        for h in entry.get("toc", []):
            index.append([url(page) + "#" + h[0], section, h[1], entry["title"], "", []])
    (OUT / "search.js").write_text(
        "const docsIndex = " + json.dumps(index, ensure_ascii=False) + ";\n", encoding="utf-8"
    )


def main():
    TEMPLATES.globals.update(url=url, code=code, repo=REPO, sections=SECTIONS, tables=TABLES)
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(HERE / "assets", OUT / "assets")
    for file in ("site.css", "site.js"):
        shutil.copyfile(HERE / file, OUT / file)
    data = {kind: json.loads(read(f"data/{kind}.json")) for kind, *_ in DEMO.values()}
    pages = {}
    for group, items in GUIDES.items():
        for link, *_ in items:
            page = link.partition("#")[0]
            if page not in pages:
                pages[page] = ("guide", "Guides", group, guide(page, data["classification"]))
    pages["api"] = ("guide", "API reference", "Overview", guide("api", data["classification"]))
    api_nav = {"Reference": [("api", "Overview", "book")]}
    for group, names in API.items():
        api_nav[group] = []
        for name in names:
            page = "api-" + slug(name)
            entry = method(name)
            api_nav[group].append((page, entry["title"], ""))
            pages[page] = ("method", "API reference", group, entry)
    for page, (kind, title, detail) in DEMO.items():
        pages[page] = ("demo", "Playground", kind.title(), demo(kind, title, detail, data[kind]))

    for shape, (title, detail) in TABLES.items():
        snapshot = json.loads(read(f"data/{shape}.json"))
        entry = demo(shape, title, detail, snapshot["dashboard"])
        entry["metrics"] = snapshot["metrics"]
        pages[shape] = ("demo", "Playground", shape.title(), entry)

    write_search_index(pages)
    # Pages caches static files for ten minutes. New markup must load matching assets.
    assets = {}
    for name in ("site.css", "site.js", "search.js"):
        version = hashlib.sha256((OUT / name).read_bytes()).hexdigest()[:12]
        assets[name] = f"{name}?v={version}"
    for page, (template, section, group, entry) in pages.items():
        nav = api_nav if section == "API reference" else GUIDES
        order = list(dict.fromkeys(p.partition("#")[0] for links in nav.values() for p, *_ in links))
        pos = order.index(page) if page in order else -1
        neighbors = [
            (url(order[i]), pages[order[i]][3]["title"]) if 0 <= i < len(order) else None
            for i in [pos - 1, pos + 1]
        ]
        html = render(
            template,
            **entry,
            page=page,
            section=section,
            group=group,
            nav=nav,
            neighbors=neighbors,
            assets=assets,
        )
        (OUT / url(page)).write_text(html, encoding="utf-8")
    validate(pages)
    print(f"Built {len(pages)} pages and checked internal links in {OUT}")


if __name__ == "__main__":
    main()
