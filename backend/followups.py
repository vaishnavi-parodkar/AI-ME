"""Splits the model's trailing marker lines off a token stream.

The chat prompt asks the model to end an answer with up to two marker lines:

    [[cards: Project A | Project B]]
    [[followups: question one | question two | question three]]

The UI renders them as project cards / tappable chips, never as text. While
streaming we hold back anything that could be the start of a marker (including
the whitespace in front of it); once a marker starts, everything after it is
captured instead of shown. `finish()` parses what was captured.

Safety properties (all unit-tested):
* a marker split across any chunk boundary is never leaked,
* malformed / unterminated / unknown-order markers are stripped, not displayed,
* text the model writes AFTER a marker is not lost: it is returned by finish().
"""
from __future__ import annotations

import re

MAX_FOLLOWUPS = 3
MAX_CARDS = 3
MAX_LEN = 140
NAMES = ("cards", "followups")

_START_RX = re.compile(r"\[\[\s*(?:cards|followups)\b", re.IGNORECASE)
# one marker segment: starts at a marker, ends at "]]" or just before the next marker start / end of text
_SEGMENT_RX = re.compile(
    r"\[\[\s*(cards|followups)\b(.*?)(?:\]\]|(?=\[\[\s*(?:cards|followups)\b)|\Z)", re.IGNORECASE | re.DOTALL
)


def _hold_index(body: str) -> int:
    """Index in `body` from which the tail might still turn into a marker start (or len(body) if none)."""
    for i in range(max(0, len(body) - 16), len(body)):
        t = body[i:].lower()
        if t[:1] != "[":
            continue
        if t == "[":
            return i
        if t[:2] != "[[":
            continue
        rest = t[2:].lstrip()
        if any(n.startswith(rest) for n in NAMES):  # "", "c", "ca", "follow"... still ambiguous
            return i
    return len(body)


def _items(raw: str, limit: int) -> list[str]:
    parts = [s.strip(" \n\t\"'") for s in raw.split("|")]
    return [s[:MAX_LEN] for s in parts if len(s) > 3][:limit]


class MarkerFilter:
    def __init__(self) -> None:
        self._buf = ""
        self._capturing = False
        self._captured = ""

    def feed(self, piece: str) -> str:
        """Return text that is safe to show now."""
        if self._capturing:
            self._captured += piece
            return ""
        self._buf += piece
        m = _START_RX.search(self._buf)
        if m:
            out = self._buf[: m.start()].rstrip()
            self._captured = self._buf[m.start():]
            self._buf, self._capturing = "", True
            return out
        body = self._buf.rstrip()
        cut = _hold_index(body)
        if cut < len(body):  # also hold the whitespace just before a possible marker
            cut = len(self._buf[:cut].rstrip())
        out, self._buf = self._buf[:cut], self._buf[cut:]
        return out

    def finish_markers(self) -> tuple[str, dict[str, list[str]]]:
        """(text that must still be shown, {"cards": [...], "followups": [...]})."""
        if not self._capturing:
            rest, self._buf = self._buf.rstrip(), ""
            return rest, {"cards": [], "followups": []}
        found: dict[str, list[str]] = {"cards": [], "followups": []}
        for m in _SEGMENT_RX.finditer(self._captured):
            name, body = m.group(1).lower(), m.group(2)
            if body.lstrip().startswith(":"):  # "[[cards Project A]]" (no colon) is malformed: dropped
                found[name] = _items(body.lstrip()[1:], MAX_CARDS if name == "cards" else MAX_FOLLOWUPS)
        leftover = _SEGMENT_RX.sub("", self._captured).strip()
        return leftover, found

    # Convenience for the common case
    def finish(self) -> tuple[str, dict[str, list[str]]]:
        return self.finish_markers()


class FollowupFilter(MarkerFilter):
    """Backwards-compatible API: finish() -> (rest, followups list). Also strips the cards marker."""

    def finish(self) -> tuple[str, list[str]]:  # type: ignore[override]
        rest, found = self.finish_markers()
        return rest, found["followups"]
