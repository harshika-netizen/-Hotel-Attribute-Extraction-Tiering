from __future__ import annotations

import re
from typing import List


SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return WS_RE.sub(" ", text or "").strip()


def sentence_split(text: str, min_len: int = 20, max_len: int = 500) -> List[str]:
    raw = SENT_SPLIT_RE.split(normalize_text(text))
    out: List[str] = []
    for sent in raw:
        s = sent.strip(" -\n\t")
        if min_len <= len(s) <= max_len:
            out.append(s)
    return out

