from __future__ import annotations

import os
import sqlite3
from datetime import datetime

from config.settings import settings
from src.domain.entities.lead import Lead
from src.domain.interfaces.repositories.i_lead_repository import ILeadRepository
from src.infrastructure.observability.app_logger import logger


class SqliteLeadRepository(ILeadRepository):

    def __init__(self) -> None:
        self.db_path = settings.DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._create_table()
        self._migrate()

    def _create_table(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS leads (
                    id         TEXT PRIMARY KEY,
                    name       TEXT NOT NULL,
                    email      TEXT NOT NULL DEFAULT '',
                    phone      TEXT NOT NULL DEFAULT '',
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _migrate(self) -> None:
        """Idempotent schema migration — adds columns introduced after initial deploy.

        SQLite does not support IF NOT EXISTS in ALTER TABLE, so we inspect
        PRAGMA table_info and only issue ALTER when the column is missing.
        This is safe to call on every startup.
        """
        with sqlite3.connect(self.db_path) as conn:
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(leads)").fetchall()}
            if "phone" not in existing_cols:
                conn.execute("ALTER TABLE leads ADD COLUMN phone TEXT NOT NULL DEFAULT ''")
                logger.info("SqliteLeadRepository | migration: added 'phone' column to leads table")

    def save_lead(self, lead: Lead) -> None:
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO leads (id, name, email, phone, session_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lead.id,
                        lead.name,
                        lead.email,
                        lead.phone,
                        lead.session_id,
                        lead.created_at.isoformat(),
                    ),
                )
        except sqlite3.Error as e:
            logger.error(f"SqliteLeadRepository.save_lead error: {e}")
            raise
        logger.info(
            f"Lead saved: {lead.name} | "
            f"email={lead.email or '-'} | phone={lead.phone or '-'}"
        )

    def get_all_leads(self, skip: int = 0, limit: int = 50) -> list[Lead]:
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """
                    SELECT id, name, email, phone, session_id, created_at
                    FROM leads
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, skip),
                )
                rows = cursor.fetchall()
        except sqlite3.Error as e:
            logger.error(f"SqliteLeadRepository.get_all_leads error: {e}")
            raise
        return [
            Lead(
                id=row[0],
                name=row[1],
                email=row[2],
                phone=row[3],
                session_id=row[4],
                created_at=datetime.fromisoformat(row[5]),
            )
            for row in rows
        ]

    def delete_lead(self, lead_id: str) -> None:
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM leads WHERE id = ?", (lead_id,))
        except sqlite3.Error as e:
            logger.error(f"SqliteLeadRepository.delete_lead error: {e}")
            raise
        logger.info(f"Lead deleted: {lead_id}")
