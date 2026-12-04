"""Split the handbook into small chunks with stable IDs.

A chunk is one or more paragraphs from a single `##` section, up to about
max_words. The ID is the section slug plus a counter, for example `meals-2`,
so citations stay readable and stable as long as the section keeps its order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    section: str
    text: str

    @property
    def indexed_text(self) -> str:
        # The section title goes in front so a paragraph that never repeats
        # the topic word ("The limit is PKR 25,000 per night") still matches it.
        return f"{self.section}. {self.text}"


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")


def _paragraphs(body: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    merged: list[str] = []
    for p in paras:
        # Keep a list together with the sentence that introduces it.
        if merged and (merged[-1].endswith(":") or p.startswith("- ")):
            merged[-1] = f"{merged[-1]}\n{p}"
        else:
            merged.append(p)
    return merged


def chunk_markdown(text: str, max_words: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    sections = re.split(r"^## +", text, flags=re.MULTILINE)
    for block in sections[1:]:
        title, _, body = block.partition("\n")
        title = title.strip()
        slug = slugify(title)
        groups: list[list[str]] = [[]]
        count = 0
        for para in _paragraphs(body):
            words = len(para.split())
            if groups[-1] and count + words > max_words:
                groups.append([])
                count = 0
            groups[-1].append(para)
            count += words
        for n, group in enumerate((g for g in groups if g), start=1):
            chunks.append(Chunk(id=f"{slug}-{n}", section=title, text="\n\n".join(group)))
    return chunks
