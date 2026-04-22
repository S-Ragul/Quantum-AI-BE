from __future__ import annotations

import os
import sqlite3
from datetime import datetime

from config.settings import settings
from src.domain.entities.subscription import Subscription
from src.domain.interfaces.repositories.i_subscription_repository import ISubscriptionRepository
from src.infrastructure.observability.app_logger import logger


class SqliteSubscriptionRepository(ISubscriptionRepository):

    def __init__(self) -> None:
        self.db_path = settings.DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._create_table()

    def _create_table(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS subscriptions (
                    id         TEXT PRIMARY KEY,
                    email      TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save(self, subscription: Subscription) -> None:
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO subscriptions (id, email, session_id, created_at) VALUES (?, ?, ?, ?)",
                    (
                        subscription.id,
                        subscription.email,
                        subscription.session_id,
                        subscription.created_at.isoformat(),
                    ),
                )
        except sqlite3.Error as e:
            logger.error(f"SqliteSubscriptionRepository.save error: {e}")
            raise
        logger.info(f"Subscription saved: {subscription.email}")

    def get_all(self, skip: int = 0, limit: int = 50) -> list[Subscription]:
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "SELECT id, email, session_id, created_at FROM subscriptions ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, skip),
                )
                rows = cursor.fetchall()
        except sqlite3.Error as e:
            logger.error(f"SqliteSubscriptionRepository.get_all error: {e}")
            raise
        return [
            Subscription(
                id=row[0],
                email=row[1],
                session_id=row[2],
                created_at=datetime.fromisoformat(row[3]),
            )
            for row in rows
        ]
