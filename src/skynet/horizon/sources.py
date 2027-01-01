"""Non-GUI source ingestion for Skynet Horizon Scanning (RSS, Atom, HTTP text, local JSONL).

Uses Python standard library only so it runs cleanly on Windows and Linux with zero
browser/GUI overhead. For JS-heavy or authenticated pages, Windows-MCP's
`Scrape(use_dom=True)` acts as the targeted fallback.
"""

from __future__ import annotations

import html
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from skynet.horizon.schemas import HorizonCategory


class HorizonSource(BaseModel):
    """Configured source monitored by the Horizon Scanning Harness."""

    name: str
    kind: Literal["rss", "url", "local_jsonl"]
    url_or_path: str
    category: HorizonCategory
    max_items: int = Field(default=8, ge=1, le=50)
    enabled: bool = True


class FetchedItem(BaseModel):
    """Normalized source document ready for 7B model triage."""

    source_name: str
    category: HorizonCategory
    title: str
    url: str = "unknown"
    published_at: str = "unknown"
    content: str


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self._chunks.append(stripped)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._chunks)).strip()


def strip_html(raw: str) -> str:
    """Convert raw HTML snippet to compact, clean plain text."""
    if not raw:
        return ""
    parser = _HTMLTextExtractor()
    parser.feed(html.unescape(raw))
    return parser.get_text()


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _child_text(elem: ET.Element, names: tuple[str, ...]) -> str:
    for child in elem:
        if _local_tag(child.tag) in names and child.text:
            return child.text.strip()
    return ""


def _atom_link(elem: ET.Element) -> str:
    for child in elem:
        if _local_tag(child.tag) == "link":
            href = child.attrib.get("href")
            if href:
                return href.strip()
            if child.text and child.text.strip():
                return child.text.strip()
    return "unknown"


def parse_rss_or_atom(
    xml_text: str,
    source: HorizonSource,
    *,
    max_content_chars: int = 2400,
) -> list[FetchedItem]:
    """Parse RSS 2.0 or Atom XML into normalized FetchedItems."""
    root = ET.fromstring(xml_text)
    root_name = _local_tag(root.tag)
    items: list[FetchedItem] = []

    if root_name == "feed":
        # Atom feed
        nodes = [c for c in root if _local_tag(c.tag) == "entry"]
        for node in nodes[: source.max_items]:
            title = strip_html(_child_text(node, ("title",))) or "(untitled)"
            link = _atom_link(node)
            published = _child_text(node, ("updated", "published")) or "unknown"
            body = _child_text(node, ("content", "summary"))
            content = strip_html(body)[:max_content_chars] or title
            items.append(
                FetchedItem(
                    source_name=source.name,
                    category=source.category,
                    title=title,
                    url=link,
                    published_at=published,
                    content=content,
                )
            )
    else:
        # RSS 2.0 / RDF
        nodes = [elem for elem in root.iter() if _local_tag(elem.tag) == "item"]
        for node in nodes[: source.max_items]:
            title = strip_html(_child_text(node, ("title",))) or "(untitled)"
            link = _child_text(node, ("link", "guid")) or "unknown"
            published = _child_text(node, ("pubdate", "date", "dc:date")) or "unknown"
            body = _child_text(node, ("encoded", "description", "summary"))
            content = strip_html(body)[:max_content_chars] or title
            items.append(
                FetchedItem(
                    source_name=source.name,
                    category=source.category,
                    title=title,
                    url=link,
                    published_at=published,
                    content=content,
                )
            )

    return items


def fetch_source(
    source: HorizonSource,
    *,
    timeout_sec: int = 15,
    max_content_chars: int = 2400,
) -> list[FetchedItem]:
    """Fetch items from a configured HorizonSource."""
    if not source.enabled:
        return []

    if source.kind == "local_jsonl":
        path = Path(source.url_or_path)
        items: list[FetchedItem] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            raw = json.loads(text)
            raw.setdefault("source_name", source.name)
            raw.setdefault("category", source.category)
            items.append(FetchedItem.model_validate(raw))
            if len(items) >= source.max_items:
                break
        return items

    req = urllib.request.Request(
        source.url_or_path,
        headers={"User-Agent": "Skynet-Horizon-Scanner/0.1 (+https://github.com/yzuercher/skynet)"},
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw_bytes = resp.read()
        body_text = raw_bytes.decode("utf-8", errors="replace")

    if source.kind == "rss":
        return parse_rss_or_atom(body_text, source, max_content_chars=max_content_chars)

    # Plain HTTP URL page
    cleaned = strip_html(body_text)[:max_content_chars]
    title_match = re.search(r"<title[^>]*>(.*?)</title>", body_text, re.IGNORECASE | re.DOTALL)
    title = strip_html(title_match.group(1)) if title_match else source.name
    return [
        FetchedItem(
            source_name=source.name,
            category=source.category,
            title=title[:140],
            url=source.url_or_path,
            published_at="unknown",
            content=cleaned,
        )
    ]


def load_sources_config(path: str | Path) -> list[HorizonSource]:
    """Load a list of HorizonSource entries from YAML or JSON."""
    cfg_path = Path(path)
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load .yaml source files (`pip install pyyaml`)."
            ) from exc
        data = yaml.safe_load(text)

    raw_sources = data.get("sources", data) if isinstance(data, dict) else data
    return [HorizonSource.model_validate(entry) for entry in (raw_sources or [])]
