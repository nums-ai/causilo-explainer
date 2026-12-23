"""Check the files and project description users get from the installed wheel."""

from importlib.metadata import distribution
from importlib.resources import files

import markdown
from bs4 import BeautifulSoup


def test_wheel_includes_package_data_and_license():
    package = files("causilo_explainer")
    assert package.joinpath("_plot.html").is_file()
    assert not package.joinpath("_dashboard.html").is_file()
    assert not package.joinpath("dashboard.py").is_file()
    assert package.joinpath("py.typed").is_file()
    dist = distribution("causilo-explainer")
    assert dist.metadata["License-Expression"] == "Apache-2.0"
    assert dist.metadata["License-File"] == "LICENSE"
    assert any(str(path).endswith(".dist-info/licenses/LICENSE") for path in dist.files)


def test_pypi_description_has_no_repository_relative_links():
    description = distribution("causilo-explainer").metadata["Description"]
    html = BeautifulSoup(markdown.markdown(description, extensions=["fenced_code"]), "html.parser")
    assert html.find("img")
    for link in html.select("a[href], img[src]"):
        target = link.get("href") or link["src"]
        assert target.startswith(("https://", "#")), target
