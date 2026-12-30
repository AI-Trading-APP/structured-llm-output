"""Shared grounding, CitationGate, and external-evidence sanitization helpers.

Extracted as part of Wave 1 (REQ-12 / structured-llm-output#4 / SEC-06) so every
consuming service (ReasoningService, tickeranalysisservice, newsservice) shares one
authoritative implementation instead of bespoke regexes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

# Match numbers including optional currency symbol, sign, commas, decimals, and %
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])\$?(-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)(%?)(?![A-Za-z0-9_])")

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CLOSE_TAG_RE = re.compile(r"</?\s*retrieved_evidence\s*>", re.IGNORECASE)

_ALLOWED_URL_RE = re.compile(r"^(https?://(www\.)?sec\.gov/|user_upload\s*:\s*.+)", re.IGNORECASE)


class CitationGateError(RuntimeError):
    """Raised when CitationGate is invoked without a grounding context (fail-closed)."""


def sanitize_external_evidence(text: str, *, max_length: int = 500) -> str:
    """Sanitize untrusted external text (e.g. news headlines) for safe prompt embedding.

    Strips ASCII control characters, neutralizes ``<retrieved_evidence>`` tag breakout
    attempts, collapses whitespace, and bounds length.
    """
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(text))
    cleaned = _CLOSE_TAG_RE.sub("[redacted-tag]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[: max_length - 1] + "…"
    return cleaned


def wrap_retrieved_evidence(items: Sequence[str]) -> str:
    """Wrap sanitized external evidence lines in explicit prompt delimiters."""
    safe_lines = [sanitize_external_evidence(item) for item in items if item and str(item).strip()]
    body = "\n".join(f"- {line}" for line in safe_lines) if safe_lines else "- (none)"
    return f"<retrieved_evidence>\n{body}\n</retrieved_evidence>"


def find_ungrounded(
    text: str,
    allowed_numbers: Iterable[float],
    *,
    tolerance: float = 0.01,
    ignore_small_integers: bool = True,
) -> list[float]:
    """Return numeric values present in ``text`` that do not match ``allowed_numbers``.

    Checks direct equality within relative/absolute ``tolerance`` and (for percentages)
    ``value / 100.0`` as well as ``value * 100.0`` to avoid false positives when models
    render ``0.12`` as ``12%``.
    """
    allowed = [float(x) for x in allowed_numbers]
    if not allowed:
        return []

    ungrounded: list[float] = []
    for match in _NUMBER_RE.finditer(text or ""):
        raw = match.group(1).replace(",", "")
        is_pct = match.group(2) == "%"
        try:
            val = float(raw)
        except ValueError:
            continue

        # Ignore tiny ordinal/count integers (e.g. "3 reasons", "2026") only when non-percent
        if ignore_small_integers and not is_pct and "." not in raw and 0 <= val <= 10:
            continue
        if not is_pct and "." not in raw and 1990 <= val <= 2099:
            continue

        candidates = [val]
        if is_pct:
            candidates.append(val / 100.0)
        else:
            candidates.append(val * 100.0)

        matched = False
        for cand in candidates:
            for ref in allowed:
                abs_diff = abs(cand - ref)
                if abs_diff <= tolerance or (ref != 0 and abs_diff / abs(ref) <= tolerance):
                    matched = True
                    break
            if matched:
                break

        if not matched:
            ungrounded.append(val)

    return ungrounded


class CitationGate:
    """Reusable pre-persistence citation and numeric grounding validator."""

    def __init__(
        self,
        *,
        allowed_numbers: Iterable[float],
        allowed_url_pattern: re.Pattern[str] | None = None,
        tolerance: float = 0.01,
    ) -> None:
        self._allowed_numbers = {float(x) for x in allowed_numbers}
        self._url_pattern = allowed_url_pattern or _ALLOWED_URL_RE
        self._tolerance = tolerance

    def check_claim(self, text: str, citation_url: str | None = None) -> str | None:
        """Return rejection reason string, or None when claim passes grounding & citation."""
        if not self._allowed_numbers:
            raise CitationGateError(
                "CitationGate invoked with empty allowed_numbers grounding context (fail-closed)."
            )
        if citation_url is not None:
            url = citation_url.strip()
            if not url or not self._url_pattern.match(url):
                return f"invalid_citation_url:{url[:80]}"

        violations = find_ungrounded(text, self._allowed_numbers, tolerance=self._tolerance)
        if violations:
            return f"ungrounded_numbers:{violations}"
        return None
