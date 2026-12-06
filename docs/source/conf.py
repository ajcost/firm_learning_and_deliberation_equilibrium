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
    "color-foreground-primary": "#ece6f7",
    "color-foreground-secondary": "#b3a8cc",
    "color-foreground-muted": "#8a7fa6",
    "color-foreground-border": "#5a4d7a",
    "color-background-primary": "#15111f",
    "color-background-secondary": "#0f0c17",
    "color-background-hover": "#2a2140",
    "color-background-hover--transparent": "#2a214000",
    "color-background-border": "#2c2342",
    "color-background-item": "#1c1729",
    "color-brand-primary": "#ff3cac",
    "color-brand-content": "#ff3cac",
    "color-brand-visited": "#d38cff",
    "color-link": "#ff3cac",
    "color-link--hover": "#2de2e6",
    "color-link--visited": "#d38cff",
    "color-link-underline": "#ff3cac55",
    "color-link-underline--hover": "#2de2e6",
    "color-header-background": "#0f0c17",
    "color-header-border": "#2c2342",
    "color-header-text": "#ece6f7",
    "color-sidebar-background": "#0f0c17",
    "color-sidebar-background-border": "#2c2342",
    "color-sidebar-brand-text": "#ff3cac",
    "color-sidebar-caption-text": "#8a7fa6",
    "color-sidebar-link-text": "#d9d1ea",
    "color-sidebar-link-text--top-level": "#ece6f7",
    "color-sidebar-item-background--current": "#2a1f3d",
    "color-sidebar-item-background--hover": "#211a33",
    "color-sidebar-item-expander-background--hover": "#211a33",
    "color-sidebar-search-background": "#1c1729",
    "color-sidebar-search-background--focus": "#241d36",
    "color-sidebar-search-border": "#3a2f57",
    "color-sidebar-search-foreground": "#ece6f7",
    "color-toc-title-text": "#8a7fa6",
    "color-toc-item-text": "#b3a8cc",
    "color-toc-item-text--hover": "#ff3cac",
    "color-toc-item-text--active": "#ff3cac",
    "color-code-background": "#1a1527",
    "color-code-foreground": "#f1ecfa",
    "color-inline-code-background": "#241d36",
    "color-highlighted-background": "#3a1f3a",
    "color-highlighted-text": "#ffffff",
    "color-highlight-on-target": "#3a1f3a",
    "color-api-background": "#1f1830",
    "color-api-background-hover": "#2a2140",
    "color-api-overall": "#8a7fa6",
    "color-api-name": "#2de2e6",
    "color-api-pre-name": "#b967ff",
    "color-api-paren": "#8a7fa6",
    "color-api-keyword": "#b967ff",
    "color-admonition-background": "#1c1729",
    "color-admonition-title--note": "#2de2e6",
    "color-admonition-title-background--note": "#2de2e622",
    "color-admonition-title--tip": "#3dffa2",
    "color-admonition-title-background--tip": "#3dffa222",
    "color-admonition-title--warning": "#ffd166",
    "color-admonition-title-background--warning": "#ffd16622",
    "color-admonition-title--danger": "#ff3cac",
    "color-admonition-title-background--danger": "#ff3cac22",
    "color-table-header-background": "#211a33",
    "color-table-border": "#2c2342",
    "color-problematic": "#ff4d6d",
}
html_theme_options = {"light_css_variables": _NEON, "dark_css_variables": _NEON}
html_css_files = [
    "https://fonts.googleapis.com/css2?family=Lato:ital,wght@0,400;0,700;0,900;1,400"
    "&family=Roboto+Mono:wght@400;500&display=swap",
    "julia_neon.css",
]
pygments_style = "dracula"
pygments_dark_style = "dracula"
