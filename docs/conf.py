"""Sphinx configuration for pyfe4ai documentation."""

import os
import re
import sys
from collections import Counter

# -- Path setup --------------------------------------------------------------
sys.path.insert(0, os.path.abspath(".."))

# -- Project information -----------------------------------------------------
project = "PyFE4AI"
copyright = "2026, Spire Studio"
author = "Spire Studio"

from pyfe4ai import __version__  # noqa: E402

# The pairing layer checks charm's group type codes when it is imported; import
# it before autodoc mocks charm (autodoc_mock_imports below), so that it sees
# the real environment (charm absent: BLS12-381 from the Rust extension only).
import pyfe4ai.primitives.pairing.pairing_backend  # noqa: E402,F401

version = __version__
release = __version__

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# references the nitpicky build (-n) cannot resolve and that are not ours: the typing alias that
# sphinx-autodoc-typehints writes for Optional / Union annotations
nitpick_ignore = [("py:data", "typing.Union")]

# -- Options for autodoc -----------------------------------------------------
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}

# -- Options for Napoleon (Google-style docstrings) --------------------------
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_include_special_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True

# -- Options for sphinx-autodoc-typehints ------------------------------------
always_document_param_types = True
typehints_defaults = "comma"

# -- Options for intersphinx -------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "gmpy2": ("https://gmpy2.readthedocs.io/en/latest", None),
}

# -- Options for autodoc imports ---------------------------------------------
# Pairing-based schemes import charm-crypto lazily; mock it so the docs build
# does not require compiling PBC/charm in CI.
autodoc_mock_imports = ["charm"]

# -- Options for HTML output -------------------------------------------------
html_theme = "furo"
templates_path = ["_templates"]  # sidebar/brand.html: the wordmark and the version
html_static_path = ["_static"]
html_css_files = ["pyfe4ai.css"]
# Static pages copied into the output: redirects from the pages of the v0.3.0
# documentation that no longer exist (api/utils.html, api/base.html,
# api/config_types.html and the source pages of moved modules) and from
# rns_modulus_review.html of 0.5.0 to where their content is now, with the old
# object anchors mapped to the new ones.
html_extra_path = ["_redirects"]
html_title = f"PyFE4AI {release}"
html_favicon = "_static/favicon.svg"
pygments_style = "a11y-light"
pygments_dark_style = "github-dark"
# Logo and brand colours: assets/branding (see its README.md); the surfaces and
# text colours are those of the project page (site/assets/css/site.css). The
# ``fe-*`` variables are used by _static/pyfe4ai.css only.
html_theme_options = {
    "light_logo": "pyfe4ai-lockup.svg",
    "dark_logo": "pyfe4ai-lockup-dark.svg",
    "light_css_variables": {
        "color-brand-primary": "#235ea3",
        "color-brand-content": "#235ea3",
        "color-brand-visited": "#4a5a8f",
        "color-foreground-primary": "#0c1626",
        "color-foreground-secondary": "#435168",
        "color-foreground-muted": "#55647b",
        "color-foreground-border": "#c3cfdf",
        "color-background-primary": "#ffffff",
        "color-background-secondary": "#f5f8fc",
        "color-background-hover": "#e9f0f9",
        "color-background-hover--transparent": "#e9f0f900",
        "color-background-border": "#dde5f0",
        "color-background-item": "#c3cfdf",
        "color-inline-code-background": "#eef3f9",
        "color-code-background": "#f5f8fc",
        "color-highlight-on-target": "#fdf1dc",
        "fe-output": "#e8900c",
        "fe-data": "#586377",
        "fe-reviewed": "#0a7066",
        "fe-experimental": "#8a5600",
        "fe-unreviewed": "#55647b",
        "fe-insecure": "#b3372f",
    },
    "dark_css_variables": {
        "color-brand-primary": "#7cb2f2",
        "color-brand-content": "#7cb2f2",
        "color-brand-visited": "#a9aef0",
        "color-foreground-primary": "#e1e8f3",
        "color-foreground-secondary": "#a9b6ca",
        "color-foreground-muted": "#8b9bb3",
        "color-foreground-border": "#33425f",
        "color-background-primary": "#0a1020",
        "color-background-secondary": "#0d1529",
        "color-background-hover": "#15213c",
        "color-background-hover--transparent": "#15213c00",
        "color-background-border": "#1c2944",
        "color-background-item": "#33425f",
        "color-inline-code-background": "#15203a",
        "color-code-background": "#0d1529",
        "color-highlight-on-target": "#3a2c0e",
        "fe-output": "#f7ae33",
        "fe-data": "#a9b6ca",
        "fe-reviewed": "#3ddccb",
        "fe-experimental": "#f7ae33",
        "fe-unreviewed": "#a9b6ca",
        "fe-insecure": "#f4837b",
    },
}

# -- Scheme status ------------------------------------------------------------
# The status counts (|n_schemes| etc.), the lists of the schemes that the
# ``standard`` profile refuses and the ``scheme-status-table`` directive are
# rendered from the registry at build time, so the docs cannot drift from the
# code.
from docutils import nodes  # noqa: E402
from docutils.statemachine import StringList  # noqa: E402
from sphinx.util.docutils import SphinxDirective  # noqa: E402

from pyfe4ai.core import registry as _registry  # noqa: E402
from pyfe4ai.core import status as _status  # noqa: E402

_status_counts = Counter(entry.status for entry in _status.SCHEME_STATUS.values())
_refused = [scheme for scheme in _registry.SCHEMES if scheme.refused]
_refused_insecure = [s.id for s in _refused if s.status.status == _status.KNOWN_INSECURE]
_refused_size = [s.id for s in _refused if s.id not in _refused_insecure]


def _id_list(ids) -> str:
    """The scheme ids as reST literals: ``a``, ``b`` and ``c``."""
    names = [f"``{i}``" for i in ids]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


rst_prolog = f"""
.. |n_schemes| replace:: {len(_status.SCHEME_STATUS)}
.. |n_reviewed| replace:: {_status_counts[_status.REVIEWED]}
.. |n_experimental| replace:: {_status_counts[_status.EXPERIMENTAL]}
.. |n_unreviewed| replace:: {_status_counts[_status.UNREVIEWED]}
.. |n_known_insecure| replace:: {_status_counts[_status.KNOWN_INSECURE]}
.. |n_refused| replace:: {len(_refused)}
.. |n_refused_size| replace:: {len(_refused_size)}
.. |refused_size| replace:: {_id_list(_refused_size)}
.. |refused_insecure| replace:: {_id_list(_refused_insecure)}
.. role:: status-reviewed
.. role:: status-experimental
.. role:: status-unreviewed
.. role:: status-known-insecure
"""


def _rst_text(text: str) -> str:
    """Escape reST inline markup in plain text."""
    return re.sub(r"([\\`*_|])", r"\\\1", text)


class SchemeStatusTable(SphinxDirective):
    """Render ``pyfe4ai.core.status.SCHEME_STATUS`` as a table."""

    def run(self):
        lines = [
            ".. list-table::",
            "   :class: scheme-table",
            "   :header-rows: 1",
            "   :widths: 32 68",
            "",
            "   * - Scheme: status, fidelity, tier",
            "     - Construction, and notes",
        ]
        for (family, variant), entry in _status.SCHEME_STATUS.items():
            note = entry.issue if entry.status == _status.KNOWN_INSECURE else entry.note
            lines += [
                f"   * - :mod:`{family}/{variant} <{entry.module}>`",
                "",
                f"       :status-{entry.status}:`{entry.status}`, {entry.fidelity}",
                "",
                f"       tier: {_rst_text(_status.tier_text(family, variant))}",
                f"     - {_rst_text(entry.reference)}",
            ]
            if note:
                lines += ["", f"       {_rst_text(note)}"]
        container = nodes.container()
        self.state.nested_parse(
            StringList(lines, source="pyfe4ai.core.status.SCHEME_STATUS"),
            self.content_offset,
            container,
        )
        return container.children


class SchemeRegistryTable(SphinxDirective):
    """Render ``pyfe4ai.core.registry.SCHEMES`` (ids, classes, kinds,
    capabilities, refusals) as a table."""

    def run(self):
        lines = [
            ".. list-table::",
            "   :class: scheme-table",
            "   :header-rows: 1",
            "   :widths: 32 42 26",
            "",
            "   * - Scheme, kind",
            "     - Classes (crypto, key generator, config)",
            "     - Capabilities",
        ]
        for scheme in _registry.SCHEMES:
            lines += [
                f"   * - ``{scheme.id}``",
                "",
                f"       ``{scheme.kind}``" + (", refused by ``standard``" if scheme.refused else ""),
                f"     - :class:`~{scheme.module}.{scheme.crypto_name}`, "
                f":class:`~{scheme.module}.{scheme.key_generator_name}`, "
                f":class:`~pyfe4ai.core.config.{scheme.config_name}`",
                "     - " + (", ".join(f"``{c}``" for c in sorted(scheme.capabilities)) or "--"),
            ]
        container = nodes.container()
        self.state.nested_parse(
            StringList(lines, source="pyfe4ai.core.registry.SCHEMES"),
            self.content_offset,
            container,
        )
        return container.children


def setup(app):
    app.add_directive("scheme-status-table", SchemeStatusTable)
    app.add_directive("scheme-registry-table", SchemeRegistryTable)
