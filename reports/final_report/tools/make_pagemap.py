"""Derive a page map (heading/caption -> page number) from a rendered PDF.

Usage:
    python make_pagemap.py preview.pdf --source fillable_report_template.md --out pagination.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import fitz

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CAPTION_RE = re.compile(r"^(Table|Figure)\s+(\d+)\.(\d+)\s*[-\u2013]\s*(.+)$")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    source = Path(args.source).read_text(encoding="utf-8").splitlines()
    keys: list[str] = []
    for line in source:
        stripped = line.strip()
        heading = re.match(r"^#{1,6}\s+(.*)$", stripped)
        if heading:
            text = heading.group(1).strip()
            keys.append(text)
            continue
        if CAPTION_RE.match(stripped):
            keys.append(stripped)

    doc = fitz.open(args.pdf)
    page_text = {}
    page_lines = {}
    for number in range(doc.page_count):
        text = doc[number].get_text("text")
        page_text[number + 1] = norm(text)
        page_lines[number + 1] = {
            norm(line) for line in text.splitlines() if line.strip()
        }

    start_page = 1
    marker = "this chapter defines the business problem"
    for page, text in page_text.items():
        if marker in text:
            start_page = page
            break

    pagemap: dict[str, str] = {}
    missing: list[str] = []
    front_keys = {"LIST OF FIGURES", "LIST OF TABLES"}
    for key in keys:
        needle = norm(key)
        prefix = needle[:80]
        found = None
        if key.upper() in front_keys:
            for page, text in page_text.items():
                if text.lstrip("0123456789 ").startswith(needle):
                    found = page
                    break
        if found is None:
            for page, lines in page_lines.items():
                if page < start_page:
                    continue
                if needle in lines:
                    found = page
                    break
        for page, text in page_text.items():
            if found is not None:
                break
            if page < start_page:
                continue
            if prefix in text:
                found = page
                break
        if found is None:
            for page, text in page_text.items():
                if page < start_page:
                    continue
                if prefix[:50] in text:
                    found = page
                    break
        if found is None:
            missing.append(key)
        else:
            pagemap[key] = str(found)

    Path(args.out).write_text(json.dumps(pagemap, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"mapped={len(pagemap)} missing={len(missing)} of {len(keys)}")
    for item in missing[:20]:
        print("  missing:", item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
