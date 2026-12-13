from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .config import (
    DEFAULT_FORMULA_POLICY,
    DEFAULT_SCRIPT_LENGTH_MODE,
    DEFAULT_SCRIPT_STYLE,
)
from .models import JobRecord, PaperRecord


class JobStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    pdf_path TEXT NOT NULL,
                    pdf_sha256 TEXT,
                    title TEXT,
                    script_path TEXT,
                    audio_path TEXT,
                    error TEXT,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    style TEXT,
                    formula_policy TEXT,
                    script_length_mode TEXT,
                    tts_chunk_chars INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "pdf_sha256" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN pdf_sha256 TEXT")
            if "style" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN style TEXT")
            if "formula_policy" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN formula_policy TEXT")
            if "script_length_mode" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN script_length_mode TEXT")
            if "tts_chunk_chars" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN tts_chunk_chars INTEGER")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    pdf_sha256 TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    original_pdf_path TEXT NOT NULL,
                    managed_pdf_path TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def create_job(
        self,
        *,
        pdf_path: Path,
        pdf_sha256: str,
        title: str | None,
        provider: str,
        model: str,
        style: str,
        formula_policy: str,
        script_length_mode: str | None = None,
        tts_chunk_chars: int | None = None,
    ) -> str:
        now = _now_iso()
        job_id = uuid4().hex
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, status, pdf_path, pdf_sha256, title, script_path, audio_path, error, provider, model, style, formula_policy, script_length_mode, tts_chunk_chars, created_at, updated_at)
                VALUES (?, 'queued', ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    str(pdf_path),
                    pdf_sha256,
                    title,
                    provider,
                    model,
                    style,
                    formula_policy,
                    script_length_mode,
                    tts_chunk_chars,
                    now,
                    now,
                ),
            )
        return job_id

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        title: str | None = None,
        script_path: Path | None = None,
        audio_path: Path | None = None,
        error: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    title = COALESCE(?, title),
                    script_path = COALESCE(?, script_path),
                    audio_path = COALESCE(?, audio_path),
                    error = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    title,
                    str(script_path) if script_path else None,
                    str(audio_path) if audio_path else None,
                    error,
                    _now_iso(),
                    job_id,
                ),
            )

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return _row_to_job(row)

    def list_jobs(self, *, limit: int = 20) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [_row_to_job(row) for row in rows]

    def list_jobs_for_pdf(self, *, pdf_sha256: str) -> list[JobRecord]:
        """Return all jobs associated with a paper hash, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE pdf_sha256 = ? ORDER BY created_at DESC",
                (pdf_sha256,),
            ).fetchall()
            return [_row_to_job(row) for row in rows]

    def upsert_paper(
        self,
        *,
        pdf_sha256: str,
        title: str,
        original_pdf_path: Path,
        managed_pdf_path: Path | None = None,
    ) -> PaperRecord:
        """Insert or update a managed paper record keyed by PDF SHA-256."""
        now = _now_iso()
        managed_str = str(managed_pdf_path) if managed_pdf_path else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO papers (pdf_sha256, title, original_pdf_path, managed_pdf_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(pdf_sha256) DO UPDATE SET
                    title = COALESCE(NULLIF(excluded.title, ''), papers.title),
                    original_pdf_path = excluded.original_pdf_path,
                    managed_pdf_path = COALESCE(excluded.managed_pdf_path, papers.managed_pdf_path),
                    updated_at = excluded.updated_at
                """,
                (pdf_sha256, title, str(original_pdf_path), managed_str, now, now),
            )
            row = conn.execute("SELECT * FROM papers WHERE pdf_sha256 = ?", (pdf_sha256,)).fetchone()
        assert row is not None
        return _row_to_paper(row)

    def get_paper(self, pdf_sha256: str) -> PaperRecord | None:
        """Return a managed paper record by SHA-256, if present."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM papers WHERE pdf_sha256 = ?", (pdf_sha256,)).fetchone()
            return _row_to_paper(row) if row is not None else None

    def list_papers(self, *, limit: int = 200) -> list[PaperRecord]:
        """Return managed papers ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM papers ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            return [_row_to_paper(row) for row in rows]

    def delete_job(self, job_id: str, *, delete_artifacts: bool = True) -> bool:
        """Delete a single job record and optionally unlink unreferenced artifacts inside data_dir."""
        with self._connect() as conn:
            row = conn.execute("SELECT script_path, audio_path FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return False
            cursor = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            if cursor.rowcount == 0:
                return False

            if delete_artifacts:
                candidates = [p for p in (row["script_path"], row["audio_path"]) if p]
                for path_str in candidates:
                    ref_row = conn.execute(
                        "SELECT 1 FROM jobs WHERE script_path = ? OR audio_path = ? LIMIT 1",
                        (path_str, path_str),
                    ).fetchone()
                    if ref_row is None:
                        self._unlink_inside_data_dir(Path(path_str))
        return True

    def delete_paper(self, *, pdf_sha256: str, delete_artifacts: bool = True) -> int:
        """Delete a paper record, all its jobs, and optionally its artifacts and managed PDF."""
        managed_pdf: str | None = None
        artifact_paths: list[Path] = []
        with self._connect() as conn:
            paper_row = conn.execute(
                "SELECT managed_pdf_path FROM papers WHERE pdf_sha256 = ?",
                (pdf_sha256,),
            ).fetchone()
            if paper_row is not None:
                managed_pdf = paper_row["managed_pdf_path"]

            job_rows = conn.execute(
                "SELECT script_path, audio_path FROM jobs WHERE pdf_sha256 = ?",
                (pdf_sha256,),
            ).fetchall()
            for row in job_rows:
                if row["script_path"]:
                    artifact_paths.append(Path(row["script_path"]))
                if row["audio_path"]:
                    artifact_paths.append(Path(row["audio_path"]))

            deleted_jobs = conn.execute("DELETE FROM jobs WHERE pdf_sha256 = ?", (pdf_sha256,)).rowcount
            deleted_paper = conn.execute("DELETE FROM papers WHERE pdf_sha256 = ?", (pdf_sha256,)).rowcount

        if delete_artifacts:
            for artifact_path in set(artifact_paths):
                self._unlink_inside_data_dir(artifact_path)
            if managed_pdf:
                self._unlink_inside_data_dir(Path(managed_pdf))
        return deleted_jobs + deleted_paper

    def _unlink_inside_data_dir(self, path: Path) -> None:
        base_dir = self.db_path.parent.resolve()
        try:
            resolved = path.expanduser().resolve()
            resolved.relative_to(base_dir)
        except (OSError, ValueError):
            return
        resolved.unlink(missing_ok=True)

    def find_cached_job(
        self,
        *,
        pdf_sha256: str,
        require_audio: bool,
        provider: str | None = None,
        model: str | None = None,
        style: str | None = None,
        formula_policy: str | None = None,
        script_length_mode: str | None = None,
    ) -> JobRecord | None:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'completed'
                  AND pdf_sha256 = ?
                  AND script_path IS NOT NULL
                ORDER BY created_at DESC
                """,
                (pdf_sha256,),
            ).fetchall()

        for row in rows:
            job = _row_to_job(row)
            if not job.script_path or not Path(job.script_path).exists():
                continue
            if require_audio and (not job.audio_path or not Path(job.audio_path).exists()):
                continue
            if not _matches_cache_field(job.provider, provider, default="", lowercase=True):
                continue
            if not _matches_cache_field(job.model, model, default="", lowercase=False):
                continue
            if not _matches_cache_field(job.style, style, default=DEFAULT_SCRIPT_STYLE, lowercase=True):
                continue
            if not _matches_cache_field(
                job.formula_policy,
                formula_policy,
                default=DEFAULT_FORMULA_POLICY,
                lowercase=True,
            ):
                continue
            if not _matches_cache_field(
                job.script_length_mode,
                script_length_mode,
                default=DEFAULT_SCRIPT_LENGTH_MODE,
                lowercase=True,
            ):
                continue
            return job
        return None

    def delete_hanging_jobs(self, *, stale_minutes: int = 10) -> int:
        stale_cutoff = datetime.now(UTC).timestamp() - (stale_minutes * 60)
        stale_cutoff_iso = datetime.fromtimestamp(stale_cutoff, tz=UTC).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                DELETE FROM jobs
                WHERE script_path IS NULL
                  AND audio_path IS NULL
                  AND status = 'queued'
                  AND updated_at <= ?
                """,
                (stale_cutoff_iso,),
            )
            return cursor.rowcount

    def clear_cache_for_pdf(self, *, pdf_sha256: str) -> int:
        artifact_paths: set[Path] = set()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT script_path, audio_path FROM jobs WHERE pdf_sha256 = ?",
                (pdf_sha256,),
            ).fetchall()
            for row in rows:
                if row["script_path"]:
                    artifact_paths.add(Path(row["script_path"]))
                if row["audio_path"]:
                    artifact_paths.add(Path(row["audio_path"]))

            cursor = conn.execute(
                "DELETE FROM jobs WHERE pdf_sha256 = ?",
                (pdf_sha256,),
            )

        for artifact_path in artifact_paths:
            self._unlink_inside_data_dir(artifact_path)
        return cursor.rowcount


def _row_to_paper(row: sqlite3.Row) -> PaperRecord:
    return PaperRecord(
        pdf_sha256=row["pdf_sha256"],
        title=row["title"],
        original_pdf_path=row["original_pdf_path"],
        managed_pdf_path=row["managed_pdf_path"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def _row_to_job(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        id=row["id"],
        status=row["status"],
        pdf_path=row["pdf_path"],
        pdf_sha256=row["pdf_sha256"] if "pdf_sha256" in row.keys() else None,
        title=row["title"],
        script_path=row["script_path"],
        audio_path=row["audio_path"],
        error=row["error"],
        provider=row["provider"],
        model=row["model"],
        style=row["style"] if "style" in row.keys() else None,
        formula_policy=row["formula_policy"] if "formula_policy" in row.keys() else None,
        script_length_mode=row["script_length_mode"] if "script_length_mode" in row.keys() else None,
        tts_chunk_chars=row["tts_chunk_chars"] if "tts_chunk_chars" in row.keys() else None,
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def _matches_cache_field(
    actual: str | None,
    expected: str | None,
    *,
    default: str,
    lowercase: bool,
) -> bool:
    """Compare an optional stored job setting against a requested cache filter."""
    if expected is None:
        return True
    actual_norm = (actual or default).strip()
    expected_norm = expected.strip()
    if lowercase:
        return actual_norm.lower() == expected_norm.lower()
    return actual_norm == expected_norm


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()
