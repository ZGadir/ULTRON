"""Sentence boundaries for completed replies sent to a local speech engine."""
import re


_BOUNDARY = re.compile(r"""[.!?…。！？]+["'”’»)\]]*(?=\s|$)|\n\s*\n""")
_TITLE = re.compile(r"\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|e\.g|i\.e)\.$", re.I)
_INITIAL = re.compile(r"(?:\b[A-Z]\.|(?:\b[A-Za-z]\.){2,})$")


def speech_segments(text):
    text = re.sub(r'[*`#_]', '', text).strip()
    start = 0
    parts = []
    for match in _BOUNDARY.finditer(text):
        part = text[start:match.end()].strip()
        if not part:
            continue
        if match.group().startswith('.') and (_TITLE.search(part) or _INITIAL.search(part)):
            continue
        # A mid-sentence hesitation is part of the same spoken phrase.
        if match.group().startswith(('...', '…')) and text[match.end():].lstrip()[:1].islower():
            continue
        parts.append(part)
        start = match.end()
    if tail := text[start:].strip():
        parts.append(tail)
    return parts
