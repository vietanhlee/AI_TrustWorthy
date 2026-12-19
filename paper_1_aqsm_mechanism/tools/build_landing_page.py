"""Sync the bilingual project page and its local assets to GitHub Pages.

Edit the repository's index.html, then run this script from any directory.
"""

from html.parser import HTMLParser
from pathlib import Path
from shutil import copyfile

REPO_ROOT = Path(__file__).resolve().parents[2]


class PageAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("src", "href") and value and value.startswith("assets/"):
                self.paths.add(value)


def main() -> None:
    page = REPO_ROOT / "index.html"
    assets = PageAssets()
    assets.feed(page.read_text(encoding="utf-8"))
    for path in [*sorted(assets.paths), page.name]:
        source = REPO_ROOT / path
        target = REPO_ROOT / "docs" / path
        if target.exists() and source.read_bytes() == target.read_bytes():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, target)
        print(f"Updated {target}")


if __name__ == "__main__":
    main()
