"""Check source links, evidence pointers and offline credits with the standard library."""

from __future__ import annotations

import re
import tomllib
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from survey import plan, report

from . import assets, build

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def headings(path):
    names = set()
    for line in path.read_text("utf8").splitlines():
        if line.startswith("#"):
            label = line.lstrip("#").strip().lower()
            names.add(re.sub(r"[^\w -]", "", label).replace(" ", "-"))
    return names


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            key = attrs["id"]
            require(key not in self.ids, "duplicate element " + key)
            self.ids.add(key)
        if "href" in attrs and tag in ("a", "use"):
            self.links.append(attrs["href"])
        if tag == "script":
            require("src" not in attrs, "external script")


def check_links(docs, anchors):
    count = 0
    for doc in docs:
        text = doc.read_text("utf8")
        require("```" not in re.sub(r"```[^`]*```", "", text), "unclosed code fence " + doc.name)
        for raw in re.findall(r"\]\(([^)\s]+)\)", text):
            u = urlsplit(raw)
            if u.scheme:
                require(u.scheme == "https", raw)
                if u.netloc.endswith(".github.io") and u.path.startswith("/asterlatch/"):
                    require(
                        u.netloc == "eeeericxiao.github.io" and u.path == "/asterlatch/",
                        "wrong lab link " + raw,
                    )
                    require(not u.fragment or u.fragment in anchors, raw)
                continue
            p = (doc.parent / unquote(u.path)).resolve() if u.path else doc
            require(p.is_relative_to(ROOT) and p.exists(), f"broken link {doc.name} {raw}")
            if u.fragment:
                require(unquote(u.fragment) in headings(p), "missing heading " + raw)
            count += 1
    return count


def main():
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text("utf8"))["package"]
    html = build.page({k: b"demo" for k in build.NAMES}, True).decode("utf8")
    require((ROOT / "LICENSE").read_text("utf8").strip() in html, "missing license")
    require(
        "CC BY-SA 4.0" in html and "David Nash" in html and "MAST" in html,
        "missing data attribution",
    )
    require(
        "v" + manifest["version"] in html and "connect-src 'none'" in html, "wrong version or mode"
    )
    p = Page()
    p.feed(html)
    p.close()
    source = manifest["repository"] + "/blob/main/"
    for link in p.links:
        if link.startswith("#"):
            require(link[1:] in p.ids, "broken page link " + link)
        elif link.startswith(source):
            require((ROOT / link.removeprefix(source)).exists(), link)
        else:
            require(link.startswith("https://"), link)
    docs = [path for root in (ROOT, ROOT / "docs", ROOT / "survey") for path in root.glob("*.md")]
    links = check_links(docs, p.ids)
    require(
        assets.receipt()["pixel_sha256"] in (ROOT / "docs/usage.md").read_text("utf8"),
        "wrong input",
    )
    require(
        plan.digest((plan.RECORDS / "freeze.json").read_bytes())
        in (ROOT / "docs/reproduce.md").read_text("utf8"),
        "wrong manifest",
    )
    r = report.report()
    for name in ("README.md", "README.zh-CN.md"):
        data = (ROOT / name).read_text("utf8")
        for m in ("hybrid", "geometric"):
            values = r["plate"][m]
            for token in (
                f"{values['passed']} / 208",
                f"{values['median_arcsec']['grid_p95']:.3f}″",
                f"{values['median_arcsec']['all_point_p50']:.3f}″",
                f"{Decimal(str(r['plate_clock']['ms'][m])):.2f} ms",
            ):
                require(token in data, f"missing {token} in {name}")
    print(len(docs), "documents", links, "relative links", len(p.ids), "unique page elements")


if __name__ == "__main__":
    main()
