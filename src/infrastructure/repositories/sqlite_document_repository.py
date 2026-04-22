from __future__ import annotations

import os
import sqlite3
from datetime import datetime

from config.settings import settings
from src.domain.entities.document import Document
from src.domain.interfaces.repositories.i_document_repository import IDocumentRepository
from src.infrastructure.observability.app_logger import logger


class SqliteDocumentRepository(IDocumentRepository):

    def __init__(self) -> None:
        self.db_path = settings.DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._create_table()

    def _create_table(self) -> None:
        with sqlite3.connect(self.db_path, timeout=10) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")

            # Migrate old table name if it exists
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='documents'"
            ).fetchone()
            if exists:
                conn.execute("ALTER TABLE documents RENAME TO knowledge_base")
                logger.info("Migrated table: documents → knowledge_base")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge_base (
                    id          TEXT PRIMARY KEY,
                    filename    TEXT NOT NULL,
                    file_hash   TEXT UNIQUE NOT NULL,
                    minio_path  TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    summary     TEXT NOT NULL DEFAULT ''
                )
                """
            )

            # Migrate existing rows that are missing the summary column
            cols = {row[1] for row in conn.execute("PRAGMA table_info(knowledge_base)")}
            if "summary" not in cols:
                conn.execute("ALTER TABLE knowledge_base ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
                logger.info("Migrated knowledge_base: added summary column")

    def save(self, doc: Document) -> None:
        try:
            with sqlite3.connect(self.db_path, timeout=10) as conn:
                conn.execute(
                    """
                    INSERT INTO knowledge_base (id, filename, file_hash, minio_path, chunk_count, uploaded_at, summary)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.id,
                        doc.filename,
                        doc.file_hash,
                        doc.minio_path,
                        doc.chunk_count,
                        doc.uploaded_at.isoformat(),
                        doc.summary,
                    ),
                )
        except sqlite3.Error as e:
            logger.error(f"SqliteDocumentRepository.save error: {e}")
            raise
        logger.info(f"Document saved: {doc.filename} | {doc.chunk_count} chunks")

    def get_by_hash(self, file_hash: str) -> Document | None:
        try:
            with sqlite3.connect(self.db_path, timeout=10) as conn:
                cursor = conn.execute(
                    "SELECT id, filename, file_hash, minio_path, chunk_count, uploaded_at, summary FROM knowledge_base WHERE file_hash = ?",
                    (file_hash,),
                )
                row = cursor.fetchone()
        except sqlite3.Error as e:
            logger.error(f"SqliteDocumentRepository.get_by_hash error: {e}")
            raise
        if row is None:
            return None
        return Document(
            id=row[0], filename=row[1], file_hash=row[2],
            minio_path=row[3], chunk_count=row[4],
            uploaded_at=datetime.fromisoformat(row[5]), summary=row[6] or "",
        )

    def get_by_filename(self, filename: str) -> Document | None:
        try:
            with sqlite3.connect(self.db_path, timeout=10) as conn:
                cursor = conn.execute(
                    "SELECT id, filename, file_hash, minio_path, chunk_count, uploaded_at, summary FROM knowledge_base WHERE filename = ?",
                    (filename,),
                )
                row = cursor.fetchone()
        except sqlite3.Error as e:
            logger.error(f"SqliteDocumentRepository.get_by_filename error: {e}")
            raise
        if row is None:
            return None
        return Document(
            id=row[0], filename=row[1], file_hash=row[2],
            minio_path=row[3], chunk_count=row[4],
            uploaded_at=datetime.fromisoformat(row[5]), summary=row[6] or "",
        )

    def get_all(self) -> list[Document]:
        try:
            with sqlite3.connect(self.db_path, timeout=10) as conn:
                cursor = conn.execute(
                    "SELECT id, filename, file_hash, minio_path, chunk_count, uploaded_at, summary FROM knowledge_base ORDER BY uploaded_at DESC"
                )
                rows = cursor.fetchall()
        except sqlite3.Error as e:
            logger.error(f"SqliteDocumentRepository.get_all error: {e}")
            raise
        return [
            Document(
                id=row[0], filename=row[1], file_hash=row[2],
                minio_path=row[3], chunk_count=row[4],
                uploaded_at=datetime.fromisoformat(row[5]), summary=row[6] or "",
            )
            for row in rows
        ]

    def delete(self, doc_id: str) -> None:
        try:
            with sqlite3.connect(self.db_path, timeout=10) as conn:
                conn.execute("DELETE FROM knowledge_base WHERE id = ?", (doc_id,))
        except sqlite3.Error as e:
            logger.error(f"SqliteDocumentRepository.delete error: {e}")
            raise
        logger.info(f"Document deleted: {doc_id}")
