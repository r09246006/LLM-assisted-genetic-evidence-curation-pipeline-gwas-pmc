from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

PARSER_V1 = "jats-evidence-v1"
# v2: (a) a space at every block/line boundary inside a node (<break/>, <p> in table cells, list items...), so
#         "rs10096633<break/>426,299" no longer becomes "rs10096633426,299";
#     (b) numeric bibliographic citations (<xref ref-type="bibr">20</xref>, "[12-14]", superscript cites) are
#         dropped, so "East Asians<sup>20</sup> and" reads "East Asians and"; author-year citations are kept.
PARSER_V2 = "jats-evidence-v2"
PARSER_VERSION = PARSER_V2
PARSER_VERSIONS = (PARSER_V1, PARSER_V2)

_SPACED_TAGS = {
    "break", "p", "list", "list-item", "td", "th", "tr", "title", "label", "caption", "def", "term", "def-item",
    "disp-formula", "disp-quote", "boxed-text", "array", "table", "tbody", "thead", "tfoot", "sec", "fn",
}
_NUMERIC_CITATION = re.compile(r"^[\[\(]?\s*\d{1,4}(?:\s*[,;\u2013\u2014\u2212-]\s*\d{1,4})*\s*[\]\)]?$")
_CUT = "\x00"  # marks where a citation was removed
_CUT_IN_BRACKETS = re.compile(r"[\[\(][\s,;\u2013\u2014\u2212\-\x00]*\x00[\s,;\u2013\u2014\u2212\-\x00]*[\]\)]")
_CUT_BEFORE_PUNCT = re.compile(r"\s*\x00[\s\x00]*(?=[.,;:])")


def local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _plain(node: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(node.itertext())).strip()


def _is_numeric_citation(node: ET.Element) -> bool:
    tag = local(node.tag)
    if tag == "xref":
        return (node.attrib.get("ref-type") or "") == "bibr" and bool(_NUMERIC_CITATION.match(_plain(node)))
    if tag == "sup":
        # superscript that only wraps numeric citations and separators, e.g. <sup><xref>20</xref>,<xref>21</xref></sup>
        xrefs = [c for c in node.iter() if local(c.tag) == "xref"]
        return bool(xrefs) and all(_is_numeric_citation(x) for x in xrefs) and bool(_NUMERIC_CITATION.match(_plain(node)))
    return False


def _render(node: ET.Element) -> str:
    """v2 text of a node: spaces at block boundaries, numeric citations replaced by a cut mark (tail text kept)."""
    out: list[str] = [node.text or ""]
    for child in node:
        if _is_numeric_citation(child):
            out.append(_CUT)
            out.append(child.tail or "")
            continue
        spaced = local(child.tag) in _SPACED_TAGS
        out.append(" " if spaced else "")
        out.append(_render(child))
        out.append(" " if spaced else "")
        out.append(child.tail or "")
    return "".join(out)


def text_of(node: ET.Element | None, v2: bool = False) -> str:
    if node is None:
        return ""
    if not v2:
        return _plain(node)
    text = _render(node)
    if _CUT in text:
        text = _CUT_IN_BRACKETS.sub(_CUT, text)       # "[<cite>, <cite>]" -> cut
        text = _CUT_BEFORE_PUNCT.sub("", text)        # "Asians <cite>." -> "Asians."
        text = text.replace(_CUT, " ")
    return re.sub(r"\s+", " ", text).strip()


def direct_child(node: ET.Element | None, tag: str) -> ET.Element | None:
    if node is None:
        return None
    return next((c for c in list(node) if local(c.tag) == tag), None)


def descendants(node: ET.Element | None, tag: str):
    if node is None:
        return []
    return [x for x in node.iter() if local(x.tag) == tag]


def first_text(node: ET.Element | None, tags: list[str], v2: bool = False) -> str:
    for tag in tags:
        for x in descendants(node, tag):
            value = text_of(x, v2)
            if value:
                return value
    return ""


def _article_id(article_meta: ET.Element | None, kinds: set[str]) -> str:
    for node in descendants(article_meta, "article-id"):
        kind = (node.attrib.get("pub-id-type") or "").lower()
        if kind in kinds:
            value = text_of(node)
            if value:
                return value
    return ""


def _normalize_pmcid(value: str) -> str:
    value = value.strip().upper()
    if value and not value.startswith("PMC") and value.isdigit():
        value = "PMC" + value
    return value


def _year(article_meta: ET.Element | None) -> str:
    pubs = descendants(article_meta, "pub-date")
    preferred = sorted(
        pubs,
        key=lambda n: 0 if (n.attrib.get("pub-type") or n.attrib.get("date-type") or "").lower() in {"epub", "electronic"} else 1,
    )
    for pub in preferred:
        y = direct_child(pub, "year")
        value = text_of(y)
        if re.fullmatch(r"\d{4}", value):
            return value
    return ""


def _table_text(node: ET.Element, v2: bool = False) -> str:
    parts: list[str] = []
    label = first_text(node, ["label"], v2)
    caption = first_text(node, ["caption"], v2)
    heading = " ".join(x for x in (label, caption) if x)
    if heading:
        parts.append(heading)
    table = next((x for x in node.iter() if local(x.tag) == "table"), None)
    if table is not None:
        for tr in descendants(table, "tr"):
            cells = [text_of(c, v2) for c in list(tr) if local(c.tag) in {"th", "td"}]
            cells = [c for c in cells if c]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts).strip()


def _body_blocks(node: ET.Element | None, v2: bool = False) -> list[str]:
    if node is None:
        return []
    out: list[str] = []

    def walk(n: ET.Element, depth: int = 0) -> None:
        tag = local(n.tag)
        if tag == "ref-list":
            return
        if tag == "sec":
            title = direct_child(n, "title")
            if title is not None:
                heading = text_of(title, v2)
                if heading:
                    out.append(f"{'#' * min(depth + 2, 6)} {heading}")
            for child in list(n):
                if child is not title:
                    walk(child, depth + 1)
            return
        if tag == "p":
            value = text_of(n, v2)
            if value:
                out.append(value)
            return
        if tag == "table-wrap":
            value = _table_text(n, v2)
            if value:
                out.append("[TABLE]\n" + value)
            return
        if tag == "fig":
            label = first_text(n, ["label"], v2)
            caption = first_text(n, ["caption"], v2)
            value = " ".join(x for x in (label, caption) if x)
            if value:
                out.append("[FIGURE CAPTION] " + value)
            return
        if tag in {"list-item"}:
            value = text_of(n, v2)
            if value:
                out.append("- " + value)
            return
        for child in list(n):
            walk(child, depth)

    walk(node)
    return out


def _dedupe_blocks(blocks: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for block in blocks:
        key = re.sub(r"\s+", " ", block).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(block.strip())
    return out


@dataclass(frozen=True)
class ParsedArticle:
    pmcid: str
    pmid: str
    title: str
    journal: str
    year: str
    article_text: str
    parser_version: str = PARSER_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def parse_pmc_xml(xml_bytes: bytes, *, expected_pmcid: str | None = None, version: str = PARSER_VERSION) -> ParsedArticle:
    if version not in PARSER_VERSIONS:
        raise ValueError(f"unknown parser version {version!r}")
    v2 = version == PARSER_V2
    root = ET.fromstring(xml_bytes)
    article = next((x for x in root.iter() if local(x.tag) == "article"), None)
    if article is None:
        raise ValueError("PMC XML contains no article element")
    front = direct_child(article, "front")
    body = direct_child(article, "body")
    back = direct_child(article, "back")
    article_meta = next((x for x in front.iter() if local(x.tag) == "article-meta"), None) if front is not None else None
    journal_meta = next((x for x in front.iter() if local(x.tag) == "journal-meta"), None) if front is not None else None

    pmcid = _normalize_pmcid(_article_id(article_meta, {"pmc", "pmcid"}))
    pmid = _article_id(article_meta, {"pmid"})
    if expected_pmcid and pmcid and pmcid != expected_pmcid.upper():
        raise ValueError(f"PMC XML identifier mismatch: expected {expected_pmcid}, found {pmcid}")
    if not pmcid and expected_pmcid:
        pmcid = expected_pmcid.upper()

    title = first_text(article_meta, ["article-title"], v2)
    journal = first_text(journal_meta, ["journal-title", "abbrev-journal-title"])
    year = _year(article_meta)

    abstract_blocks: list[str] = []
    for abstract in descendants(article_meta, "abstract"):
        abstract_blocks.extend(_body_blocks(abstract, v2))
        if not abstract_blocks:
            value = text_of(abstract, v2)
            if value:
                abstract_blocks.append(value)

    body_blocks = _body_blocks(body, v2)

    disclosure_blocks: list[str] = []
    # Funding and author-note disclosures commonly live in front; acknowledgements and fn-groups in back.
    for container, labels in (
        (article_meta, {"funding-group", "author-notes", "fn-group", "permissions"}),
        (back, {"ack", "funding-group", "fn-group", "notes"}),
    ):
        if container is None:
            continue
        for node in container.iter():
            tag = local(node.tag)
            if tag in labels:
                value = text_of(node, v2)
                if value:
                    disclosure_blocks.append(f"[{tag.upper()}] {value}")

    sections = [f"[TITLE]\n{title or '(title not reported)'}"]
    if abstract_blocks:
        sections.append("[ABSTRACT]\n" + "\n\n".join(_dedupe_blocks(abstract_blocks)))
    if body_blocks:
        sections.append("[BODY]\n" + "\n\n".join(_dedupe_blocks(body_blocks)))
    if disclosure_blocks:
        sections.append("[ACKNOWLEDGEMENTS / FUNDING / DISCLOSURES]\n" + "\n\n".join(_dedupe_blocks(disclosure_blocks)))
    article_text = "\n\n".join(sections).strip()
    if not article_text:
        raise ValueError("PMC article representation is empty")

    return ParsedArticle(pmcid=pmcid, pmid=pmid, title=title, journal=journal, year=year, article_text=article_text,
                         parser_version=version)
