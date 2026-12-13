from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True)
class PaperRecord:
    pdf_sha256: str
    title: str
    original_pdf_path: str
    managed_pdf_path: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(slots=True)
class JobRecord:
    id: str
    status: str
    pdf_path: str
    pdf_sha256: str | None
    title: str | None
    script_path: str | None
    audio_path: str | None
    error: str | None
    provider: str
    model: str
    style: str | None
    formula_policy: str | None
    script_length_mode: str | None
    tts_chunk_chars: int | None
    created_at: datetime
    updated_at: datetime
