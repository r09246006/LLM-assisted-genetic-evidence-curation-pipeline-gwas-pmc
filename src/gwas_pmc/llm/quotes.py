"""Locate the model's ``main_result_quote`` in the article text it was given.

The quote is provenance for reviewers and the RAG answer, so what we store must be article text. The model's own
transcription often differs from the article representation in ways that do not change meaning: trailing period,
capitalisation, spacing around symbols, "x" for "×", "10^-8" for "10⁻⁸", or table cells joined with " | ". Treating
each of these as a failed extraction (and re-running a ~7k-token reasoning call) is expensive and rarely helps.

``verify_quote`` therefore resolves a quote in three steps and never raises:

1. ``verbatim``   the quote occurs after presentation-only normalisation (NFKC, dash/quote variants, whitespace).
2. ``normalized`` it occurs after also ignoring case, whitespace, table separators, "^", "×"/"x" and trailing
                  punctuation; the stored quote becomes the matching article span.
3. ``snapped``    a fuzzy alignment finds an article span (similarity >= ``min_score``, or the quote's characters
                  found in order with an elided middle) that contains every number, rsID, allele letter and
                  effect-direction word of the model's quote, with the same negation; the stored quote becomes
                  that article span.

Anything else is ``unverified``: the stored quote is set to null and the model's text is kept in the check record for
reviewers. ``too_long`` (more than ``max_words``) is handled the same way.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

QUOTE_CHECK_VERSION = "quote-check-v1"

def _chars(*codes: int) -> str:
    return "".join(map(chr, codes))


# Code points are listed numerically so that invisible characters stay visible in the source.
_DASH_CHARS = _chars(0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0x2043, 0xFE63, 0xFF0D)
_DASHES = dict.fromkeys(map(ord, _DASH_CHARS), "-")
_QUOTES = {**dict.fromkeys((0x2018, 0x2019, 0x201A, 0x2032), "'"), **dict.fromkeys((0x201C, 0x201D, 0x201E, 0x2033), '"')}
# multiplication signs -> "x"; the middle dot (0xB7) is a decimal point in Lancet-style numbers
_TIMES = {**dict.fromkeys((0x00D7, 0x2715, 0x2A2F, 0x22C5), "x"), 0x00B7: "."}
# table cell separators, caret, markdown emphasis, zero-width characters, soft hyphen
_DROP = set("|^*" + _chars(0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD))
_EDGE = ".,;:'\" " + _chars(0x2026)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_RSID = re.compile(r"rs\d+", re.IGNORECASE)
_ALLELE = re.compile(r"(?<![A-Za-z])[ACGT]{1,2}(?![A-Za-z])")  # "T allele", "rs123-AA", "G/T", "rs1000778T"
_POLARITY = re.compile(
    r"\b(?:high|low|great|small|increas|decreas|elevat|reduc|rais|lower|positiv|negativ|invers|risk|protect|"
    r"benefic|harm|gain|loss)\w*|[\u2191\u2193]", re.IGNORECASE)
_NEGATION = re.compile(r"\b(?:not|no|non|neither|nor|without|lack\w*|absen\w*|fail\w*)\b", re.IGNORECASE)


def presentation_normalize(value: str) -> str:
    """Normalisation used by the original verbatim check (kept for the ``verbatim`` status)."""
    value = unicodedata.normalize("NFKC", value).translate(_DASHES).translate(_QUOTES)
    return re.sub(r"\s+", " ", value).strip()


def canonical(text: str) -> tuple[str, list[int]]:
    """Canonical form for matching plus, for every canonical character, its index in ``text``."""
    out: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch):
            if c.isspace() or c in _DROP or unicodedata.category(c) == "Cf":
                continue
            c = c.translate(_DASHES).translate(_QUOTES).translate(_TIMES)
            for folded in c.casefold():
                out.append(folded)
                index.append(i)
    return "".join(out), index


def _strip_edges(c: str) -> str:
    return c.strip(_EDGE)


@dataclass(frozen=True)
class QuoteCheck:
    status: str               # verbatim | normalized | snapped | unverified | too_long | none
    quote: str | None         # what is stored as main_result_quote (article text, or None)
    model_quote: str | None   # what the model returned
    score: float | None = None
    article_offset: int | None = None  # start of the stored quote in article_text, when located
    version: str = QUOTE_CHECK_VERSION

    @property
    def kept(self) -> bool:
        return self.quote is not None

    def to_dict(self) -> dict:
        return asdict(self)


def _source_span(article_text: str, start: int, end: int) -> tuple[str, int]:
    """Article substring [start, end) widened to whole words, whitespace collapsed."""
    while start > 0 and article_text[start - 1].isalnum() and article_text[start].isalnum():
        start -= 1
    while end < len(article_text) and article_text[end - 1].isalnum() and article_text[end].isalnum():
        end += 1
    return re.sub(r"\s+", " ", article_text[start:end]).strip(), start


def _tokens(value: str) -> set[str]:
    """Meaning-bearing tokens: numbers, rsIDs, allele letters/genotypes and effect-direction words."""
    norm = presentation_normalize(value).translate(_TIMES)
    return ({n.replace(",", "") for n in _NUMBER.findall(norm)}
            | {r.lower() for r in _RSID.findall(norm)}
            | {"allele:" + a for a in _ALLELE.findall(norm)}
            | {"dir:" + w.lower()[:6] for w in _POLARITY.findall(norm)})


def _same_meaning(quote: str, span: str) -> bool:
    """A fuzzy match may add article context but must not change a number, rsID, allele, direction or negation."""
    return _tokens(quote) <= _tokens(span) and bool(_NEGATION.search(quote)) == bool(_NEGATION.search(span))


def _candidate_starts(q: str, a: str, k: int, max_hits: int = 25) -> list[int]:
    votes: dict[int, int] = {}
    stride = max(1, (len(q) - k) // 40)
    for j in range(0, len(q) - k + 1, stride):
        gram = q[j:j + k]
        hits = [m.start() for m in re.finditer(re.escape(gram), a)]
        if not hits or len(hits) > max_hits:
            continue
        for pos in hits:
            bucket = (pos - j) // 8
            votes[bucket] = votes.get(bucket, 0) + 1
    best = sorted(votes.items(), key=lambda kv: -kv[1])[:4]
    return [b * 8 for b, _ in best]


_STOP = re.compile(r"[.!?;:]\s|\||\n")  # sentence end, table cell or block boundary
_OPENERS = "([{'\""
_CLOSERS = ")]}'\"%"


def _boundaries(lo: int, hi: int, a_index: list[int], text: str, *, start: bool) -> list[int]:
    """Canonical positions in [lo, hi] where a quote may start (or end) on a word boundary of the source text."""
    out = []
    for c in range(max(0, lo), min(len(a_index), hi) + (0 if start else 1)):
        if start:
            i = a_index[c]
            ch = text[i]
            if (ch.isalnum() or ch in _OPENERS) and (i == 0 or not (text[i - 1].isalnum() and ch.isalnum())):
                out.append(c)
        elif c > 0:
            i = a_index[c - 1] + 1
            ch = text[i - 1]
            if (ch.isalnum() or ch in _CLOSERS) and (i >= len(text) or not (ch.isalnum() and text[i].isalnum())):
                out.append(c)
    return out


@dataclass(frozen=True)
class _Alignment:
    score: float     # SequenceMatcher ratio between the quote and the article span
    coverage: float  # share of the quote's characters found, in order, in the span
    start: int
    end: int


def _align(q: str, a: str, a_index: list[int], text: str) -> _Alignment | None:
    """Best fuzzy alignment of canonical quote ``q`` in canonical article ``a``, snapped to word boundaries."""
    m = len(q)
    starts: list[int] = []
    for k in (12, 8, 6):
        starts = _candidate_starts(q, a, k)
        if starts:
            break
    best: _Alignment | None = None
    for s in starts:
        lo = max(0, s - m // 3)
        window = a[lo:s + m + m // 3]
        blocks = [b for b in SequenceMatcher(None, q, window, autojunk=False).get_matching_blocks() if b.size >= 3]
        if not blocks:
            continue
        first, last = blocks[0], blocks[-1]
        first_b, last_e = lo + first.b, lo + last.b + last.size
        # The quote may start/end with text the article words differently: search word boundaries between the
        # first/last matching block and where the unmatched quote prefix/suffix would put the edge.
        # Edges never move across a sentence end, table cell or block boundary that the quote did not match.
        src_first, src_last = a_index[first_b], a_index[last_e - 1] + 1
        cand_s = [c for c in _boundaries(first_b - first.a - 6, first_b, a_index, text, start=True)
                  if not _STOP.search(text[a_index[c]:src_first])] or [first_b]
        tail = m - last.a - last.size
        cand_e = [c for c in _boundaries(last_e, last_e + tail + 6, a_index, text, start=False)
                  if not _STOP.search(text[src_last:a_index[c - 1] + 1])] or [last_e]
        for cs in cand_s[-12:]:
            for ce in cand_e[:12]:
                if ce <= cs:
                    continue
                sm = SequenceMatcher(None, q, a[cs:ce], autojunk=False)
                score = sm.ratio()
                if best is None or score > best.score:
                    covered = sum(b.size for b in sm.get_matching_blocks())
                    best = _Alignment(score, covered / m, cs, ce)
    return best


def _keep_end_punct(quote: str, text: str, end: int) -> int:
    last = quote.rstrip()[-1:]
    if last and last in ".;:!?)" and end < len(text) and text[end] == last:
        return end + 1
    return end


def verify_quote(quote: str | None, article_text: str, *, max_words: int = 40, min_score: float = 0.85,
                 min_coverage: float = 0.95, min_snap_chars: int = 24) -> QuoteCheck:
    """Resolve ``quote`` against ``article_text``; see the module docstring. Never raises."""
    if quote is None or not quote.strip():
        return QuoteCheck("none", None, quote)
    if len(quote.split()) > max_words:
        return QuoteCheck("too_long", None, quote)

    norm_quote = presentation_normalize(quote)
    if norm_quote and norm_quote in presentation_normalize(article_text):
        return QuoteCheck("verbatim", quote, quote, 1.0)

    q = _strip_edges(canonical(quote)[0])
    if not q:
        return QuoteCheck("unverified", None, quote)
    a, a_index = canonical(article_text)

    pos = a.find(q)
    if pos >= 0:
        end = _keep_end_punct(quote, article_text, a_index[pos + len(q) - 1] + 1)
        span, offset = _source_span(article_text, a_index[pos], end)
        return QuoteCheck("normalized", span, quote, 1.0, offset)

    if len(q) < min_snap_chars:
        return QuoteCheck("unverified", None, quote)
    found = _align(q, a, a_index, article_text)
    if found is None:
        return QuoteCheck("unverified", None, quote)
    end = _keep_end_punct(quote, article_text, a_index[found.end - 1] + 1)
    span, offset = _source_span(article_text, a_index[found.start], end)
    close = found.score >= min_score or found.coverage >= min_coverage  # reworded edges, or an elided middle
    # A fuzzy match must not paper over a changed number, rsID, allele or direction, and must stay a short quote.
    if close and _same_meaning(quote, span) and len(span.split()) <= max_words + 10:
        return QuoteCheck("snapped", span, quote, round(found.score, 4), offset)
    return QuoteCheck("unverified", None, quote, round(found.score, 4))
