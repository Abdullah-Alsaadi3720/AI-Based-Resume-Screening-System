"""Text preprocessing and simple section extraction for resumes and job descriptions."""
from __future__ import annotations

import re
from typing import Dict, List, Optional


def clean_text(text: str) -> str:
    """Lowercase, normalize whitespace, remove control chars and common artifacts."""
    if text is None:
        return ""
    t = text
    t = t.replace("\r\n", "\n")
    t = re.sub(r"\s+", " ", t)
    t = t.strip()
    t = t.lower()
    # remove non-printable
    t = re.sub(r"[^\x20-\x7E\n]", " ", t)
    return t


SECTION_HEADERS = ["experience", "education", "skills", "projects", "certifications"]


def extract_sections(text: str) -> Dict[str, str]:
    """Naive section extraction using headers; falls back to whole text under 'summary'."""
    t = clean_text(text)
    sections: Dict[str, str] = {h: "" for h in SECTION_HEADERS}
    # Split on header-like lines
    parts = re.split(r"\n+", t)
    current = "summary"
    sections[current] = ""
    for line in parts:
        line_strip = line.strip()
        if not line_strip:
            continue
        for h in SECTION_HEADERS:
            if line_strip.startswith(h):
                current = h
                break
        sections.setdefault(current, "")
        sections[current] += (" " + line_strip)
    # If no specific sections were filled, put everything in summary
    if not any(sections[h] for h in SECTION_HEADERS):
        sections = {h: "" for h in SECTION_HEADERS}
        sections["summary"] = t
    return sections


def parse_resume_record(rec: Dict) -> Dict:
    """Normalize a resume record dict, ensuring text and optional proxy labels exist."""
    text = rec.get("text") or rec.get("resume_text") or ""
    cleaned = clean_text(text)
    sections = extract_sections(cleaned)
    out = {
        "id": rec.get("id"),
        "name": rec.get("name"),
        "text": cleaned,
        "sections": sections,
    }
    # propagate optional proxies
    if "gender_proxy" in rec:
        out["gender_proxy"] = rec["gender_proxy"]
    if "role" in rec:
        out["role"] = rec["role"]
    return out
