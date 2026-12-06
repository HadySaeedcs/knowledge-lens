"""Read the course's Markdown guides and produce heading-aware word windows."""
from dataclasses import dataclass
from pathlib import Path
import re
from zipfile import ZipFile

GUIDES = tuple(f"labs/lab{number:02}/README.md" for number in range(2, 9)) + (
    "labs/lab08/disaster_recovery_plan.md",)


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading: str
    text: str


def chunk_markdown(text, source, size=100, overlap=20):
    """Keep headings as metadata and slide a word window within each section.

    Preserve internal newlines and punctuation; the last window may be shorter.
    A fenced code block cannot accidentally create a Markdown section.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    sections, headings, lines = [], [], []
    fence = None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            symbol = marker.group(1)[0]
            if fence is None:
                fence = symbol
            elif fence == symbol:
                fence = None
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", line) if fence is None else None
        if heading:
            sections.append((" > ".join(title for _, title in headings), "\n".join(lines)))
            depth = len(heading.group(1))
            headings = [(d, title) for d, title in headings if d < depth]
            headings.append((depth, heading.group(2)))
            lines = []
        else:
            lines.append(line)
    sections.append((" > ".join(title for _, title in headings), "\n".join(lines)))
    chunks = []
    for heading, body in sections:
        words = list(re.finditer(r"\S+", body))
        for start in range(0, len(words), size - overlap):
            end = min(start + size, len(words))
            passage = body[words[start].start():words[end - 1].end()]
            chunks.append(Chunk(f"{source}#{len(chunks)+1:03}", source, heading, passage))
            if end == len(words):
                break
    return chunks


def load_chunks(root, size=100, overlap=20):
    """Use the fixed corpus, failing explicitly rather than silently omitting a lab."""
    root = Path(root)
    chunks = []
    for source in GUIDES:
        chunks.extend(chunk_markdown((root / source).read_text(encoding="utf-8"),
                                     source, size, overlap))
    return chunks


def acquire_from_zip(archive, destination):
    """Copy only the eight specified guide files from the supplied course archive."""
    with ZipFile(archive) as zipped:
        for source in GUIDES:
            matches = [name for name in zipped.namelist()
                       if name == source or name.endswith("/" + source)]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one archive entry for {source}")
            target = Path(destination) / source
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zipped.read(matches[0]))
