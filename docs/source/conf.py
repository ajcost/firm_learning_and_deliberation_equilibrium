import sys
from pathlib import Path

# The docs CI installs only docs/requirements.txt, not the package, so autodoc imports
# `firm_learning_reasoning` from src/ directly. parents[2] is the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

project = "Experience and Reasoning"
copyright = "2026, Adam Costarino"
author = "Adam Costarino"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",
    # the docstrings carry real mathematics, so render it
    "sphinx.ext.mathjax",
]

autosummary_generate = True

# The docstrings carry the maths, so keep them in source order rather than alphabetising:
# a class reads the way it was written.
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "private-members": True,
    "exclude-members": (
        "_abc_impl,_is_protocol,_is_runtime_protocol,_protocol_attrs,_non_callable_proto_members"
    ),
}

# Nothing here is installed, so the scientific stack is mocked rather than pulled into the
# docs build: autodoc only needs to import the modules to read their docstrings, and these
# are the third-party packages the library imports.
autodoc_mock_imports = [
    "numpy",
    "scipy",
    "matplotlib",
    "pandas",
    "quantecon",
    "tqdm",
    "cycler",
]

# Both live in docs/, one level up from this file; Sphinx resolves them relative to the
# config directory, so they need the "../" rather than an absolute path.
templates_path = ["../_templates"]

html_theme = "furo"
html_static_path = ["../_static"]

_NEON = {
    "font-stack": "Lato, 'Helvetica Neue', Arial, sans-serif",
    "font-stack--monospace": "'Roboto Mono', SFMono-Regular, Menlo, monospace",
    "color-foreground-primary": "#e6e3ec",
    "color-foreground-secondary": "#b0abbd",
    "color-foreground-muted": "#8a8597",
    "color-foreground-border": "#555064",
    "color-background-primary": "#16141c",
    "color-background-secondary": "#100f14",
    "color-background-hover": "#262331",
    "color-background-hover--transparent": "#26233100",
    "color-background-border": "#2a2733",
    "color-background-item": "#1b1922",
    "color-brand-primary": "#c9729e",
    "color-brand-content": "#c9729e",
    "color-brand-visited": "#b39ccf",
    "color-link": "#c9729e",
    "color-link--hover": "#7fb3c2",
    "color-link--visited": "#b39ccf",
    "color-link-underline": "#c9729e55",
    "color-link-underline--hover": "#7fb3c2",
    "color-header-background": "#100f14",
    "color-header-border": "#2a2733",
    "color-header-text": "#e6e3ec",
    "color-sidebar-background": "#100f14",
    "color-sidebar-background-border": "#2a2733",
    "color-sidebar-brand-text": "#c9729e",
    "color-sidebar-caption-text": "#8a8597",
    "color-sidebar-link-text": "#d4d0dc",
    "color-sidebar-link-text--top-level": "#e6e3ec",
    "color-sidebar-item-background--current": "#252230",
    "color-sidebar-item-background--hover": "#201e28",
    "color-sidebar-item-expander-background--hover": "#201e28",
    "color-sidebar-search-background": "#1b1922",
    "color-sidebar-search-background--focus": "#22202a",
    "color-sidebar-search-border": "#34303f",
    "color-sidebar-search-foreground": "#e6e3ec",
    "color-toc-title-text": "#8a8597",
    "color-toc-item-text": "#b0abbd",
    "color-toc-item-text--hover": "#c9729e",
    "color-toc-item-text--active": "#c9729e",
    "color-code-background": "#1a1820",
    "color-code-foreground": "#ece9f1",
    "color-inline-code-background": "#22202a",
    "color-highlighted-background": "#33283a",
    "color-highlighted-text": "#ffffff",
    "color-highlight-on-target": "#33283a",
    "color-api-background": "#1e1c25",
    "color-api-background-hover": "#262331",
    "color-api-overall": "#8a8597",
    "color-api-name": "#7fb3c2",
    "color-api-pre-name": "#a291d1",
    "color-api-paren": "#8a8597",
    "color-api-keyword": "#a291d1",
    "color-admonition-background": "#1b1922",
    "color-admonition-title--note": "#7fb3c2",
    "color-admonition-title-background--note": "#7fb3c222",
    "color-admonition-title--tip": "#8cbf9f",
    "color-admonition-title-background--tip": "#8cbf9f22",
    "color-admonition-title--warning": "#d4b26a",
    "color-admonition-title-background--warning": "#d4b26a22",
    "color-admonition-title--danger": "#c9729e",
    "color-admonition-title-background--danger": "#c9729e22",
    "color-table-header-background": "#201e28",
    "color-table-border": "#2a2733",
    "color-problematic": "#d9707f",
}
html_theme_options = {"light_css_variables": _NEON, "dark_css_variables": _NEON}
html_css_files = [
    "https://fonts.googleapis.com/css2?family=Lato:ital,wght@0,400;0,700;0,900;1,400"
    "&family=Roboto+Mono:wght@400;500&display=swap",
    "julia_neon.css",
]
pygments_style = "nord"
pygments_dark_style = "nord"
