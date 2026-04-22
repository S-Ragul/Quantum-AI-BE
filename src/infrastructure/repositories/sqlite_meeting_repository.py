from __future__ import annotations

import os
import sqlite3
from datetime import datetime

from config.settings import settings
from src.domain.entities.meeting_request import MeetingRequest
from src.domain.interfaces.repositories.i_meeting_repository import IMeetingRepository
from src.infrastructure.observability.app_logger import logger


class SqliteMeetingRepository(IMeetingRepository):

    def __init__(self) -> None:
        self.db_path = settings.DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._create_table()

    def _create_table(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meetings (
                    id             TEXT PRIMARY KEY,
                    name           TEXT NOT NULL,
                    email          TEXT NOT NULL,
                    preferred_time TEXT NOT NULL,
                    session_id     TEXT NOT NULL,
                    created_at     TEXT NOT NULL
                )
                """
            )

    def save(self, meeting: MeetingRequest) -> None:
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO meetings (id, name, email, preferred_time, session_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        meeting.id,
                        meeting.name,
                        meeting.email,
                        meeting.preferred_time,
                        meeting.session_id,
                        meeting.created_at.isoformat(),
                    ),
                )
        except sqlite3.Error as e:
            logger.error(f"SqliteMeetingRepository.save error: {e}")
            raise
        logger.info(f"Meeting request saved: {meeting.name} | {meeting.email} | {meeting.preferred_time}")

    def get_all(self, skip: int = 0, limit: int = 50) -> list[MeetingRequest]:
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "SELECT id, name, email, preferred_time, session_id, created_at "
                    "FROM meetings ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, skip),
                )
                rows = cursor.fetchall()
        except sqlite3.Error as e:
            logger.error(f"SqliteMeetingRepository.get_all error: {e}")
            raise
        return [
            MeetingRequest(
                id=row[0],
                name=row[1],
                email=row[2],
                preferred_time=row[3],
                session_id=row[4],
                created_at=datetime.fromisoformat(row[5]),
            )
            for row in rows
        ]
