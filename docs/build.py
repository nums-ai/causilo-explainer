"""Build static documentation and replay synthetic examples without weights."""

import json
import re
from pathlib import Path

import markdown
from pygments.formatters import HtmlFormatter

from causilo_explainer import PredictionDashboard

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "build" / "site"
REPO = "https://github.com/nums-ai/causilo-explainer"
PAGES = {
    "index": "Live demo",
    "getting-started": "Get started",
    "prediction-analysis": "Guide",
    "feature-shapley": "Shapley",
    "api": "API",
}


def link(page, name, active):
    current = ' aria-current="page"' if page == active else ""
    return f'<a href="{page}.html"{current}>{name}</a>'


def demo(kind):
    classifier = kind == "classification"
    heading = "Customer churn" if classifier else "Daily rentals"
    prompt = (
        "Select tickets or visits to explore the response curve. Try a lower target below."
        if classifier
        else "Tuesday is rainy at 24°C. Compare a dry day with a warmer day."
    )
    tabs = link("index", "Classification", "index" if classifier else "")
    tabs += link("regression", "Regression", "" if classifier else "regression")
    data = json.loads((HERE / "data" / f"{kind}.json").read_text(encoding="utf-8"))
    dashboard = PredictionDashboard(data, None)
    dashboard.save_html(OUT / f"{kind}-dashboard.html")
    return f"""
    <div class="intro">
      <div><h1>{heading}</h1><p>{prompt}</p></div>
      <nav class="tabs" aria-label="Examples">{tabs}</nav>
    </div>
    {dashboard.to_html(fragment=True)}
    <div class="foot">Synthetic data · Causilo 1.5.1 Light · Precomputed predictions
      <a href="{kind}-dashboard.html" download>Download HTML ↓</a>
      <a href="{REPO}/blob/main/examples/demo_data.py">Python source ↗</a>
    </div>"""


def guide(page):
    md = markdown.Markdown(extensions=["fenced_code", "codehilite", "tables", "toc"])
    article = md.convert((HERE / f"{page}.md").read_text(encoding="utf-8"))
    article = re.sub(r'href="([a-z-]+)\.md([#"])', r'href="\1.html\2', article)
    return f'<div class="guide"><aside>On this page{md.toc}</aside><article>{article}</article></div>'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    styles = (HERE / "site.css").read_text(encoding="utf-8")
    styles += HtmlFormatter(style="friendly").get_style_defs(".codehilite")
    (OUT / "site.css").write_text(styles, encoding="utf-8")
    for page in [*PAGES, "regression"]:
        active = "index" if page == "regression" else page
        nav = "".join(link(key, name, active) for key, name in PAGES.items())
        if active == "index":
            body = demo("classification" if page == "index" else "regression")
        else:
            body = guide(page)
        html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{PAGES[active]} · Causilo Explainer</title>
<link rel="stylesheet" href="site.css"></head>
<body><header class="top"><div>
<a class="brand" href="index.html"><svg width="29" height="29" viewBox="0 0 30 30" aria-hidden="true">
<rect width="30" height="30" rx="8" fill="#00786b"/>
<path d="M7 20V13M15 23V7M23 17V10" stroke="white" stroke-width="3.6" stroke-linecap="round"/>
</svg>Causilo Explainer</a><nav aria-label="Documentation">{nav}</nav>
<a href="{REPO}">GitHub ↗</a></div></header>
<main>{body}</main>
<footer>Experimental · These explanations describe model behavior and do not establish causality.</footer>
</body></html>"""
        (OUT / f"{page}.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
