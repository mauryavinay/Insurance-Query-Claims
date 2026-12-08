"""PDF-to-JSONL chunking pipeline for the ACKO insurance policy corpus.

The pipeline performs the following steps:
1. Reads every PDF in the configured input directory.
2. Extracts text and tables separately on each PDF page.
3. Builds numbered heading paths for text sections and clauses.
4. Keeps each detected table as one standalone chunk.
5. Adds tenant, version, role, source, and citation metadata to every chunk.
6. Writes all results to a JSON Lines (JSONL) file for downstream RAG indexing.

Run directly:
    python chunk_pdfs.py

The command-line options in :func:`parse_args` allow the input, output,
tenant, policy version, effective date, access role, and insurer to be changed.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Iterator

import pdfplumber


# HEADING_RE recognizes Roman-numeral or numeric headings, for example:
# "III Coverage", "3 Benefits", or "3.4.2 Family physician".
HEADING_RE = re.compile(
    r"^(?P<number>(?:[IVX]+(?:\.[IVX]+)*|\d+(?:\.\d+)*)(?:\.?)?)\s+"
    r"(?P<title>.+)$",
    re.IGNORECASE,
)

# CLAUSE_RE recognizes nested numeric clauses, for example "2.1" or "4.2.7".
CLAUSE_RE = re.compile(r"^(?P<number>\d+(?:\.\d+)+)\.?(?:\s+)(?P<title>.*)$")

# Used to identify likely table captions. A matching line on a page is stored
# in the table chunk metadata.
CAPTION_RE = re.compile(r"^(?:table|schedule|annexure)\b", re.IGNORECASE)


def infer_policy_name(filename: Path) -> str:
    """Return a readable policy name inferred from a PDF filename.

    This helper is not currently used by the main pipeline, but is useful when
    callers need to convert names such as "acko__health__wordings" into a more
    readable label.
    """
    stem = filename.stem
    stem = stem.replace("__", " - ").replace("_", " ")
    return stem.rsplit(".", 1)[0].strip()


def policy_metadata_from_args(filename: Path, args: argparse.Namespace) -> dict:
    """Build metadata shared by all chunks created from one policy PDF.

    The policy ID and filename come from the source document. Tenant, version,
    effective date, access role, and insurer are supplied through CLI arguments
    or their configured defaults.
    """
    policy_id = filename.stem
    return {
        "tenant_id": args.tenant_id,
        "policy_version": args.policy_version or policy_id,
        "effective_date": args.effective_date,
        "access_role": args.access_role,
        "policy_id": policy_id,
        "insurer": args.insurer,
        "document_name": filename.name,
    }


def markdown_table(table: list[list[str | None]]) -> str:
    """Convert an extracted table into Markdown while preserving table shape.

    Every row and column from pdfplumber is retained as a single string. None
    values are converted to empty cells, line breaks inside cells are flattened,
    and a Markdown separator row is inserted after the header.
    """
    rows = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in table]
    if not rows:
        return ""

    # Tables from PDF parsers can occasionally contain uneven rows. Padding
    # them here ensures that all Markdown rows contain the same column count.
    width = max((len(row) for row in rows), default=0)
    rows = [row + [""] * (width - len(row)) for row in rows]

    header = rows[0]
    separator = ["---"] * width
    body = rows[1:] if len(rows) > 1 else []

    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(separator) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def clean_line(line: str) -> str:
    """Normalize whitespace and remove leading/trailing spaces from one line."""
    return re.sub(r"\s+", " ", line).strip()


def is_heading(line: str) -> tuple[bool, str]:
    """Determine whether a line is a policy heading.

    Returns:
        A tuple containing:
        * True and the heading text when the line is a heading.
        * False and an empty string when the line is ordinary text.

    Table-of-contents dotted leaders are ignored because they describe page
    locations rather than document structure. Additional checks reduce false
    positives from ordinary sentences that begin with a number.
    """
    line = clean_line(line)
    if not line:
        return False, ""

    # Lines containing repeated dots are usually table-of-contents entries.
    if re.search(r"\.{3,}", line):
        return False, ""

    match = HEADING_RE.match(line)
    if not match:
        return False, ""

    number = match.group("number").rstrip(".")
    title = clean_line(match.group("title"))

    # Nested numbered clauses and Roman-numeral sections are headings.
    if CLAUSE_RE.match(line) or re.match(r"^[IVX]+(?:\.\d+)*\.?\s", line, re.I):
        return True, f"{number} {title}".strip()

    # Numeric headings are accepted only when their title is reasonably short.
    if re.match(r"^\d+(?:\.\d*)*(?:\.)?\s", line) and len(title) <= 100:
        return True, f"{number} {title}".strip()

    return False, ""


def split_text_by_heading(text: str) -> list[tuple[list[str], str, int | None]]:
    """Split page text into sections and return their heading paths.

    The heading hierarchy is inferred from the numeric depth. For example:
    * "3" is a top-level section.
    * "3.4" is nested below it.
    * "3.4.2" is nested one level further.

    The returned tuple contains the heading path, the text under that heading,
    and a reserved local-page hint. The current implementation resolves the
    actual page number in :func:`chunk_pdf`.
    """
    sections: list[tuple[list[str], list[str]]] = []
    heading_path: list[str] = []

    for line in text.splitlines():
        line = clean_line(line)
        if not line:
            continue

        is_section_heading, heading_text = is_heading(line)
        if is_section_heading:
            number = heading_text.split(" ", 1)[0]

            # Numeric depth is based on dot count. Roman-numeral and single
            # numeric sections are depth 1; 3.4 is depth 2; 3.4.2 is depth 3.
            depth = (
                1
                if ("." not in number and not number.isdigit())
                or (number.isdigit() and len(number) == 1)
                else number.count(".") + 1
            )

            # Pop siblings and ancestors so the new heading starts at the
            # correct level in the heading hierarchy.
            while len(heading_path) >= depth:
                heading_path.pop()

            heading_path.append(heading_text)
            sections.append((heading_path.copy(), []))
        elif sections:
            # Text before the first detected heading is not included. Text
            # after a heading belongs to the most recently detected heading.
            sections[-1][1].append(line)

    return [(path, "\n".join(body), None) for path, body in sections if body]


def table_caption(page_text: str, table_y: float | None = None) -> str:
    """Find a table, schedule, or annexure caption on the current page.

    ``table_y`` is reserved for future coordinate-based matching. Current
    matching searches the extracted page text for the first likely caption.
    """
    if not page_text:
        return ""

    candidates = [line.strip() for line in page_text.splitlines() if line.strip()]
    for line in candidates:
        if CAPTION_RE.match(line):
            return clean_line(line)

    return ""


def normalize_repeated_line(line: str) -> str:
    """Normalize line numbers and whitespace for repeated-header detection."""
    line = re.sub(r"\d+", "#", clean_line(line))
    return re.sub(r"\s+", " ", line).strip()


def join_wrapped_lines(lines: list[str]) -> list[str]:
    """Join visually wrapped lines while preserving bullets and numbered clauses."""
    result: list[str] = []
    starts_new_unit = re.compile(
        r"^(?:\d+(?:\.\d+)*\.?(?:\s)|(?:[IVX]+(?:\.\d+)*)\.?\s|[•▪-]\s|\(?[a-z]\)\s|\(?[ivx]+\)\s)",
        re.IGNORECASE,
    )
    for line in lines:
        line = clean_line(line)
        if not line:
            continue
        if result and not starts_new_unit.match(line):
            previous = result[-1]
            if previous and not re.search(r"[.!?;:]$", previous):
                result[-1] = f"{previous} {line}"
                continue
        result.append(line)
    return result


def extract_layout_lines(page, table_bboxes: list[tuple]) -> list[tuple[str, int | None, float]]:
    """Extract text outside table regions while preserving page-level line order."""
    try:
        filtered = page.filter(
            lambda obj: not any(
                float(obj["x0"] or 0) >= bbox[0] - 2
                and float(obj["x1"] or 0) <= bbox[2] + 2
                and float(obj["top"] or 0) >= bbox[1] - 2
                and float(obj["bottom"] or 0) <= bbox[3] + 2
                for bbox in table_bboxes
            )
        )
        text = filtered.extract_text(x_tolerance=2, y_tolerance=3) or ""
    except Exception:
        text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""

    return [(clean_line(line), None, 10.0) for line in text.splitlines() if clean_line(line)]


def layout_heading(line: str) -> tuple[bool, str]:
    """Detect headings conservatively without treating definitions or phone numbers as headings."""
    line = clean_line(line)
    if not line or len(line) > 140:
        return False, ""
    if re.search(r"\.\.{3,}|(?:\d{3,5}\s*[-–]\s*\d{4,})", line):
        return False, ""
    if line.rstrip().endswith((".", ";", ",", ":")):
        return False, ""
    if re.match(r"^(?:Page\s+\d+|IRDAI\s|Web:|Toll\s|Mail:|Acko\b)", line, re.I):
        return False, ""

    match = HEADING_RE.match(line)
    if not match:
        return False, ""

    number = match.group("number").rstrip(".")
    title = clean_line(match.group("title"))
    if not title or re.search(r"\bmeans\b", title, re.I):
        return False, ""
    return True, f"{number} {title}".strip()


def pack_chunks(units: list[str], min_chars: int = 300, max_chars: int = 1200) -> list[str]:
    """Pack section units into meaningful bounded chunks."""
    chunks: list[str] = []
    buffer = ""
    for unit in units:
        unit = clean_line(unit)
        if not unit:
            continue
        if buffer and len(buffer) + len(unit) + 1 > max_chars:
            chunks.append(buffer.strip())
            buffer = unit
        else:
            buffer = f"{buffer}\n{unit}".strip()

    if buffer:
        if chunks and len(buffer) < min_chars:
            chunks[-1] = f"{chunks[-1]}\n{buffer}".strip()
        else:
            chunks.append(buffer.strip())
    return chunks


def stable_chunk_id(pdf_path: Path, chunk_type: str, page_start: int, page_end: int,
                    text: str) -> str:
    digest = hashlib.sha256(
        f"{pdf_path.name}|{chunk_type}|{page_start}|{page_end}|{text}".encode("utf-8")
    ).hexdigest()
    return digest[:24]


def chunk_pdf(pdf_path: Path, args: argparse.Namespace) -> Iterator[dict]:
    """Create cleaned, packed text chunks and meaningful standalone table chunks."""
    base_metadata = policy_metadata_from_args(pdf_path, args)
    base_metadata["source_pdf"] = str(pdf_path)

    with pdfplumber.open(pdf_path) as pdf:
        page_records: list[dict] = []
        repeated_counts: collections.Counter[str] = collections.Counter()

        for page_number, page in enumerate(pdf.pages, start=1):
            table_bboxes = [tuple(table.bbox) for table in page.find_tables()]
            extracted = extract_layout_lines(page, table_bboxes)
            lines = join_wrapped_lines([item[0] for item in extracted])

            line_counts = set(normalize_repeated_line(line) for line in lines)
            repeated_counts.update(line_counts)
            page_records.append({
                "page_number": page_number,
                "lines": lines,
                "page": page,
                "table_bboxes": table_bboxes,
            })

        repeated_threshold = max(3, int(len(page_records) * 0.30))
        repeated_lines = {
            line for line, count in repeated_counts.items()
            if count >= repeated_threshold
        }

        heading_path: list[str] = []
        section_units: list[str] = []
        section_start = 1

        def flush_section() -> Iterator[dict]:
            nonlocal section_units, section_start
            if not section_units:
                return
            packed = pack_chunks(section_units)
            for packed_text in packed:
                text = packed_text.strip()
                if len(text) < 40:
                    continue
                yield make_text_chunk(
                    clean_text=text,
                    heading_path=heading_path.copy(),
                    base_metadata=base_metadata,
                    pdf_path=pdf_path,
                    page_start=section_start,
                    page_end=section_start,
                )
            section_units = []

        seen_text: set[str] = set()

        for record in page_records:
            page_number = record["page_number"]
            page = record["page"]

            tables = page.extract_tables()
            for table_index, table in enumerate(tables, start=1):
                if not table or len(table) < 2:
                    continue

                width = max(len(row) for row in table)
                if width <= 1:
                    continue

                rows = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in table]
                rows = [row for row in rows if any(cell for cell in row)]
                if len(rows) < 2:
                    continue

                table_text = markdown_table(rows)
                normalized_table = re.sub(r"\s+", " ", table_text).strip().lower()
                if normalized_table in seen_text:
                    continue
                seen_text.add(normalized_table)

                table_id = stable_chunk_id(pdf_path, "table", page_number, page_number, table_text)
                yield {
                    "text": table_text,
                    "metadata": {
                        **base_metadata,
                        "chunk_id": table_id,
                        "chunk_type": "table",
                        "heading_path": heading_path.copy(),
                        "heading_path_text": " > ".join(heading_path),
                        "page_start": page_number,
                        "page_end": page_number,
                        "citation": f"{pdf_path.name} p.{page_number}",
                        "caption": "",
                        "table_index": table_index,
                    },
                }

            for line in record["lines"]:
                if normalize_repeated_line(line) in repeated_lines:
                    continue

                is_heading, heading_text = layout_heading(line)
                if is_heading:
                    yield from flush_section()

                    number = heading_text.split(" ", 1)[0]
                    depth = 1
                    if number.isdigit() and len(number) == 1:
                        depth = 1
                    elif "." in number:
                        depth = number.count(".") + 1
                    else:
                        depth = 1

                    while len(heading_path) >= depth:
                        heading_path.pop()
                    heading_path.append(heading_text)
                    section_start = page_number
                    continue

                if heading_path:
                    section_units.append(line)

        yield from flush_section()


def make_text_chunk(clean_text: str, heading_path: list[str], base_metadata: dict,
                    pdf_path: Path, page_start: int, page_end: int) -> dict:
    """Create a bounded text chunk with stable IDs and clean page metadata."""
    text = clean_text.strip()
    context = " > ".join(heading_path)
    prefixed_text = f"{context}\n{text}" if context else text
    chunk_id = stable_chunk_id(pdf_path, "text", page_start, page_end, prefixed_text)
    return {
        "text": prefixed_text,
        "metadata": {
            **base_metadata,
            "chunk_id": chunk_id,
            "chunk_type": "text",
            "heading_path": heading_path,
            "heading_path_text": context,
            "page_start": page_start,
            "page_end": page_end,
            "citation": f"{pdf_path.name} p.{page_start}" if page_start == page_end else f"{pdf_path.name} pp.{page_start}-{page_end}",
        },
    }


def validate_metadata(metadata: dict) -> None:
    """Fail fast if a mandatory RAG access or version field is missing."""
    required = ("tenant_id", "policy_version", "effective_date", "access_role")
    missing = [key for key in required if metadata[key] in (None, "")]
    if missing:
        raise ValueError(f"Missing required metadata: {', '.join(missing)}")


def parse_args() -> argparse.Namespace:
    """Define command-line options for document discovery and output metadata."""
    parser = argparse.ArgumentParser(description="Chunk ACKO policy PDFs")
    parser.add_argument("--input-dir", default="Dataset/rag/corpus/acko",
                        help="Directory containing source PDFs")
    parser.add_argument("--output", default="Rag/chunking/acko_chunks.jsonl",
                        help="Destination JSONL file")
    parser.add_argument("--tenant-id", default="acko",
                        help="Tenant identifier stored on every chunk")
    parser.add_argument("--policy-version", default=None,
                        help="Policy version; defaults to the PDF filename")
    parser.add_argument("--effective-date", default="unknown",
                        help="Policy effective date")
    parser.add_argument("--access-role", default="claim_processor",
                        help="Role allowed to retrieve or use these chunks")
    parser.add_argument("--insurer", default="Acko General Insurance Limited",
                        help="Insurer name stored in chunk metadata")
    parser.add_argument("--glob", default="*.pdf",
                        help="Filename pattern used inside the input directory")
    return parser.parse_args()


def main() -> int:
    """Run the complete PDF chunking pipeline.

    PDF discovery and processing order are deterministic: filenames are sorted,
    and each PDF's pages are processed from page 1 onward. The output file is
    recreated on every run so stale chunks are not retained from previous runs.
    """
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_path = Path(args.output).resolve()

    # Creating the parent directory allows the script to work even if Rag or
    # chunking folders were not created before execution.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}", file=sys.stderr)
        return 2

    count = 0

    # "w" creates a fresh JSONL file, preventing chunks from a previous run
    # from remaining after the input corpus changes.
    with output_path.open("w", encoding="utf-8") as output:
        for pdf_path in sorted(input_dir.glob(args.glob)):
            for chunk in chunk_pdf(pdf_path, args):
                validate_metadata(chunk["metadata"])
                output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                count += 1

    print(f"Wrote {count} chunks from {len(list(input_dir.glob(args.glob)))} PDFs to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
