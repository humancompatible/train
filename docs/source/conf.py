# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
from importlib.metadata import PackageNotFoundError, version as _pkg_version

sys.path.insert(0, os.path.abspath("../../src"))

# -- Project information -----------------------------------------------------

GITHUB_USER = "humancompatible"
GITHUB_REPO = "train"
GITHUB_URL = f"https://github.com/{GITHUB_USER}/{GITHUB_REPO}"

project = "humancompatible-train"
author = "Andrii Kliachkin, Adam Bosak, Gilles Bareilles, Jana Lepsova, Jakub Marecek"
copyright = f"2026, {author}"
try:
    release = _pkg_version("humancompatible-train")
except PackageNotFoundError:
    release = ""
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]

templates_path = ["_templates"]
exclude_patterns = []

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

autoclass_content = "both"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- MyST / notebooks --------------------------------------------------------

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
]
myst_url_schemes = ("http", "https", "mailto")

nb_toctree = False
nb_number_headings = False
nb_execution_show_tb = False
# "off" skips running the tutorials, for a fast local build of the layout.
nb_execution_mode = os.environ.get("NB_EXECUTION_MODE", "cache")
nb_execution_timeout = 180

# -- Tutorial data -----------------------------------------------------------
# The fairness tutorials load ACS census data with folktables, which downloads it from
# census.gov into data/ next to the notebook on first use. That download sometimes fails,
# and folktables then carries on with a missing or truncated file. So the data is
# downloaded here, once per build, with retries and an integrity check; the notebooks
# then find a complete copy.

ACS_URL = "https://www2.census.gov/programs-surveys/acs"
ACS_FILES = {
    # file in tutorials/data/2018/1-Year/: (URL, member to extract from the zip, or None)
    "psam_p12.csv": (f"{ACS_URL}/data/pums/2018/1-Year/csv_pfl.zip", "psam_p12.csv"),
    "definition.csv": (f"{ACS_URL}/tech_docs/pums/data_dict/PUMS_Data_Dictionary_2018.csv", None),
}


def _download_acs_data(attempts=4):
    import io
    import time
    import zipfile
    from pathlib import Path

    import requests

    datadir = Path(__file__).parent / "tutorials" / "data" / "2018" / "1-Year"
    datadir.mkdir(parents=True, exist_ok=True)

    for name, (url, member) in ACS_FILES.items():
        target = datadir / name
        if target.is_file():
            continue
        for attempt in range(1, attempts + 1):
            try:
                response = requests.get(url, timeout=600)
                response.raise_for_status()
                if member is None:
                    content = response.content
                else:
                    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                        content = archive.read(member)  # verifies the CRC
                # Write to a temporary name first, so a failure never leaves a partial file.
                partial = target.with_suffix(".part")
                partial.write_bytes(content)
                partial.replace(target)
                print(f"Downloaded tutorial data {name}")
                break
            except Exception as error:
                print(f"Downloading tutorial data {name} failed (attempt {attempt}/{attempts}): {error}")
                if attempt < attempts:
                    time.sleep(15 * attempt)


if nb_execution_mode != "off":
    _download_acs_data()

# -- HTML output -------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "humancompatible.train"
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_show_sourcelink = False
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")

html_theme_options = {
    "logo": {"text": "humancompatible.train"},
    "navbar_align": "left",
    "header_links_before_dropdown": 6,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "icon_links": [
        {"name": "GitHub", "url": GITHUB_URL, "icon": "fa-brands fa-github"},
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/humancompatible-train/",
            "icon": "fa-brands fa-python",
        },
    ],
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "show_toc_level": 2,
    "use_edit_page_button": True,
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
}

html_context = {
    "github_user": GITHUB_USER,
    "github_repo": GITHUB_REPO,
    "github_version": "main",
    "doc_path": "docs/source",
    "default_mode": "auto",
}

# The landing page is full width: no left navigation.
html_sidebars = {"index": []}
