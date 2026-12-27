"""Data preparation for TestWise AI: load, clean, chunk.

Uses only the Python standard library (no heavy packages yet).
"""

import re
from pathlib import Path


ALLOWED_EXTENSIONS = {".txt", ".md"}


def load_document(path: str | Path) -> str:
    """Read a text file and return its contents as a string.

    WHY: Get the raw text into the program so we can process it.
    """
    file_path = Path(path)
    # encoding="utf-8" handles most text safely on any OS.
    return file_path.read_text(encoding="utf-8")


def save_upload(filename: str, content: bytes, upload_dir: str | Path = "data/uploads") -> Path:
    """Save an uploaded file safely into the uploads folder.

    WHY: We only accept .txt and .md files, and we write them to a
    dedicated folder so uploads never overwrite existing documents.
    Returns the path where the file was saved.
    """
    path = Path(filename)
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Only {', '.join(ALLOWED_EXTENSIONS)} files are allowed.")

    dest_dir = Path(upload_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / path.name
    # Avoid overwriting: add a number if the name already exists.
    counter = 1
    while dest_path.exists():
        dest_path = dest_dir / f"{path.stem}_{counter}{path.suffix}"
        counter += 1

    dest_path.write_bytes(content)
    return dest_path


def clean_text(text: str) -> str:
    """Remove extra whitespace, blank lines, and stray spaces.

    Steps:
    - Collapse runs of spaces/tabs into a single space.
    - Remove blank lines.
    - Strip leading/trailing whitespace on each line.
    """
    # Replace 2+ spaces or tabs with a single space.
    text = re.sub(r"[ \t]+", " ", text)
    # Split into lines, drop empty/whitespace-only lines.
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    # Join back with single newlines.
    return "\n".join(lines)


def chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """Split cleaned text into manageable chunks.

    Strategy: split on section headers (lines with '=='), then group
    sections together until adding another would exceed max_chars.

    WHY: Small, focused chunks improve retrieval and LLM accuracy.
    """
    sections = re.split(r"\n(?:==.*==\n)", text)
    # The above split keeps headers attached; fall back to paragraph
    # split on double newlines if no sections were found.
    if len(sections) == 1:
        sections = text.split("\n\n")

    chunks: list[str] = []
    current = ""
    for section in sections:
        section = section.strip()
        if not section:
            continue
        # If a single section already fits, start or continue a chunk.
        if current and len(current) + len(section) + 1 > max_chars:
            chunks.append(current.strip())
            current = section
        else:
            current = f"{current}\n{section}".strip() if current else section
    if current:
        chunks.append(current.strip())
    return chunks