"""Display the checked-out package version, including in local previews."""

import tomllib
from pathlib import Path


def on_page_markdown(markdown, *, page, **kwargs):
    if page.is_homepage:
        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        version = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
        return markdown.replace("@SATKIT_VERSION@", version)
    return markdown
