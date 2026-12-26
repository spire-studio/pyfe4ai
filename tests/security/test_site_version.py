"""Every version the site names is the package version (regression test).

In the 0.4.1 release, site/index.html line 12 (og:description) still ended "Version 0.4.0." while the pill, the
citations and pyfe4ai.__version__ said 0.4.1."""

import pathlib
import re

import pyfe4ai

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_every_version_the_site_names_is_the_package_version():
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    named = re.findall(r"Version (\d+\.\d+\.\d+)", html)
    assert named, "the site names no version"
    # a release candidate is of the version the site names
    assert set(named) == {re.match(r"\d+\.\d+\.\d+", pyfe4ai.__version__).group(0)}, named
