"""Guardian accounts, sessions, household settings, and daily usage limits."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import unicodedata
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class AccountError(RuntimeError):
    """Base error for account operations."""


class AuthenticationError(AccountError):
    """Raised when credentials or a session are invalid."""


class AccountConflictError(AccountError):
    """Raised when an account already exists."""


class UsageLimitError(AccountError):
    """Raised when a household reaches a configured daily limit."""


class BetaInviteError(AccountError):
    """Raised when a private-beta invitation cannot be used."""


class AccountService:
    """Local private-beta account service backed by SQLite."""

    EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    TIME_PATTERN = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")

    def __init__(
        self,
        database_path: Path,
        *,
        require_invite: bool = False,
    ) -> None:
        self.database_path = Path(database_path)
        self.require_invite = require_invite
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)

    @staticmethod
    def _iso(value: datetime) -> str:
        return value.isoformat()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS guardians (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS guardian_sessions (
                    id TEXT PRIMARY KEY,
                    guardian_id TEXT NOT NULL REFERENCES guardians(id),
                    token_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_guardian_sessions_token
                    ON guardian_sessions(token_hash, revoked_at, expires_at);

                CREATE TABLE IF NOT EXISTS guardian_settings (
                    guardian_id TEXT PRIMARY KEY REFERENCES guardians(id),
                    daily_book_limit INTEGER NOT NULL DEFAULT 3,
                    daily_screen_minutes INTEGER NOT NULL DEFAULT 20,
                    bedtime_start TEXT NOT NULL DEFAULT '20:00',
                    timezone TEXT NOT NULL DEFAULT 'Asia/Tokyo',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_usage (
                    guardian_id TEXT NOT NULL REFERENCES guardians(id),
                    local_date TEXT NOT NULL,
                    books_created INTEGER NOT NULL DEFAULT 0,
                    screen_seconds INTEGER NOT NULL DEFAULT 0,
                    night_books INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (guardian_id, local_date)
                );

                CREATE TABLE IF NOT EXISTS beta_invites (
                    id TEXT PRIMARY KEY,
                    code_hash TEXT NOT NULL UNIQUE,
                    label TEXT NOT NULL,
                    max_uses INTEGER NOT NULL DEFAULT 1,
                    use_count INTEGER NOT NULL DEFAULT 0,
                    expires_at TEXT NOT NULL,
                    disabled_at TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            guardian_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(guardians)")
            }
            if "terms_version" not in guardian_columns:
                connection.execute(
                    "ALTER TABLE guardians ADD COLUMN terms_version TEXT"
                )
            if "terms_accepted_at" not in guardian_columns:
                connection.execute(
                    "ALTER TABLE guardians ADD COLUMN terms_accepted_at TEXT"
                )
            if "invite_id" not in guardian_columns:
                connection.execute(
                    "ALTER TABLE guardians ADD COLUMN invite_id TEXT"
                )
            usage_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(daily_usage)")
            }
            if "night_books" not in usage_columns:
                connection.execute(
                    "ALTER TABLE daily_usage"
                    " ADD COLUMN night_books INTEGER NOT NULL DEFAULT 0"
                )

    @staticmethod
    def _normalize_email(email: str) -> str:
        normalized = email.strip().lower()
        if len(normalized) > 254 or not AccountService.EMAIL_PATTERN.match(
            normalized
        ):
            raise ValueError("有効なメールアドレスを入力してください")
        return normalized

    @staticmethod
    def _validate_password(password: str) -> None:
        if len(password) < 10:
            raise ValueError("パスワードは10文字以上にしてください")
        if len(password) > 128:
            raise ValueError("パスワードは128文字以下にしてください")

    @staticmethod
    def _password_hash(password: str, salt: bytes) -> str:
        return hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=2**14,
            r=8,
            p=1,
            dklen=32,
        ).hex()

    @staticmethod
    def _token_hash(token: str) -> str:
        return hashlib.sha256(token.encode("ascii")).hexdigest()

    @staticmethod
    def _normalize_invite(code: str) -> str:
        """全角・空白・ハイフンの違いや、O と 0 などの打ちまちがいをそろえる。"""
        plain = unicodedata.normalize("NFKC", code).strip().upper()
        letters = re.sub(r"[^A-Z0-9]", "", plain)
        match = re.search(r"BETA([0-9A-FOIL]{12})$", letters)
        if not match:
            return plain
        body = match[1].translate(str.maketrans("OIL", "011"))
        return f"BETA-{body[:6]}-{body[6:]}"

    @classmethod
    def _invite_hash(cls, code: str) -> str:
        normalized = cls._normalize_invite(code)
        if not normalized:
            raise BetaInviteError("招待コードを入力してください")
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def create_invite(
        self,
        *,
        label: str,
        max_uses: int = 1,
        expires_days: int = 14,
        code: str | None = None,
    ) -> dict[str, Any]:
        """Create an invitation and return the plaintext code once."""
        normalized_label = label.strip()
        if not normalized_label:
            raise ValueError("label must not be empty")
        if not 1 <= max_uses <= 100:
            raise ValueError("max_uses must be between 1 and 100")
        if not 1 <= expires_days <= 365:
            raise ValueError("expires_days must be between 1 and 365")
        plaintext = (
            code.strip().upper()
            if code
            else f"BETA-{secrets.token_hex(3).upper()}-{secrets.token_hex(3).upper()}"
        )
        invite_id = uuid4().hex
        now = self._now()
        expires_at = now + timedelta(days=expires_days)
        with self._lock, self._connect() as connection:
            try:
                connection.execute(
                    """
                    INSERT INTO beta_invites (
                        id, code_hash, label, max_uses, use_count,
                        expires_at, created_at
                    ) VALUES (?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        invite_id,
                        self._invite_hash(plaintext),
                        normalized_label,
                        max_uses,
                        self._iso(expires_at),
                        self._iso(now),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise BetaInviteError("同じ招待コードがすでに存在します") from exc
        return {
            "id": invite_id,
            "code": plaintext,
            "label": normalized_label,
            "max_uses": max_uses,
            "use_count": 0,
            "expires_at": self._iso(expires_at),
        }

    def _resolve_invite(
        self,
        connection: sqlite3.Connection,
        code: str | None,
    ) -> sqlite3.Row | None:
        if not self.require_invite:
            return None
        if not code:
            raise BetaInviteError("登録にはベータ招待コードが必要です")
        row = connection.execute(
            """
            SELECT id, max_uses, use_count, expires_at, disabled_at
            FROM beta_invites WHERE code_hash = ?
            """,
            (self._invite_hash(code),),
        ).fetchone()
        now = self._iso(self._now())
        if row is None:
            raise BetaInviteError("招待コードが正しくありません")
        if row["disabled_at"] is not None:
            raise BetaInviteError("この招待コードは停止されています")
        if row["expires_at"] <= now:
            raise BetaInviteError("この招待コードの期限が切れています")
        if row["use_count"] >= row["max_uses"]:
            raise BetaInviteError("この招待コードは使用上限に達しています")
        return row

    def _create_session(
        self, connection: sqlite3.Connection, guardian_id: str
    ) -> str:
        token = secrets.token_urlsafe(32)
        now = self._now()
        connection.execute(
            """
            INSERT INTO guardian_sessions (
                id, guardian_id, token_hash, created_at, expires_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                uuid4().hex,
                guardian_id,
                self._token_hash(token),
                self._iso(now),
                self._iso(now + timedelta(days=30)),
            ),
        )
        return token

    def register(
        self,
        email: str,
        password: str,
        *,
        invite_code: str | None = None,
        terms_version: str | None = None,
    ) -> tuple[dict[str, str], str]:
        normalized_email = self._normalize_email(email)
        self._validate_password(password)
        salt = secrets.token_bytes(16)
        guardian_id = uuid4().hex
        now = self._iso(self._now())
        with self._lock, self._connect() as connection:
            invite = self._resolve_invite(connection, invite_code)
            try:
                connection.execute(
                    """
                    INSERT INTO guardians (
                        id, email, password_hash, password_salt, created_at,
                        terms_version, terms_accepted_at, invite_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        guardian_id,
                        normalized_email,
                        self._password_hash(password, salt),
                        salt.hex(),
                        now,
                        terms_version,
                        now if terms_version else None,
                        invite["id"] if invite else None,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise AccountConflictError(
                    "このメールアドレスは登録済みです"
                ) from exc
            if invite is not None:
                connection.execute(
                    """
                    UPDATE beta_invites
                    SET use_count = use_count + 1
                    WHERE id = ? AND use_count < max_uses
                    """,
                    (invite["id"],),
                )
            connection.execute(
                """
                INSERT INTO guardian_settings (
                    guardian_id, daily_book_limit, daily_screen_minutes,
                    bedtime_start, timezone, updated_at
                ) VALUES (?, 3, 20, '20:00', 'Asia/Tokyo', ?)
                """,
                (guardian_id, now),
            )
            token = self._create_session(connection, guardian_id)
        return {"id": guardian_id, "email": normalized_email}, token

    def login(self, email: str, password: str) -> tuple[dict[str, str], str]:
        normalized_email = self._normalize_email(email)
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, email, password_hash, password_salt
                FROM guardians WHERE email = ?
                """,
                (normalized_email,),
            ).fetchone()
            if row is None:
                raise AuthenticationError(
                    "メールアドレスまたはパスワードが違います"
                )
            actual = self._password_hash(
                password, bytes.fromhex(row["password_salt"])
            )
            if not hmac.compare_digest(actual, row["password_hash"]):
                raise AuthenticationError(
                    "メールアドレスまたはパスワードが違います"
                )
            token = self._create_session(connection, row["id"])
        return {"id": row["id"], "email": row["email"]}, token

    def authenticate(self, token: str | None) -> dict[str, str]:
        if not token:
            raise AuthenticationError("ログインしてください")
        now = self._iso(self._now())
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT guardians.id, guardians.email
                FROM guardian_sessions
                JOIN guardians ON guardians.id = guardian_sessions.guardian_id
                WHERE guardian_sessions.token_hash = ?
                  AND guardian_sessions.revoked_at IS NULL
                  AND guardian_sessions.expires_at > ?
                """,
                (self._token_hash(token), now),
            ).fetchone()
        if row is None:
            raise AuthenticationError(
                "セッションの有効期限が切れました。再ログインしてください"
            )
        return {"id": row["id"], "email": row["email"]}

    def logout(self, token: str | None) -> None:
        if not token:
            return
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE guardian_sessions SET revoked_at = ?
                WHERE token_hash = ? AND revoked_at IS NULL
                """,
                (self._iso(self._now()), self._token_hash(token)),
            )

    def verify_password(self, guardian_id: str, password: str) -> None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT password_hash, password_salt
                FROM guardians WHERE id = ?
                """,
                (guardian_id,),
            ).fetchone()
        if row is None:
            raise AuthenticationError("保護者アカウントが見つかりません")
        actual = self._password_hash(
            password, bytes.fromhex(row["password_salt"])
        )
        if not hmac.compare_digest(actual, row["password_hash"]):
            raise AuthenticationError("パスワードが違います")

    def delete_account(self, guardian_id: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                "DELETE FROM daily_usage WHERE guardian_id = ?",
                (guardian_id,),
            )
            connection.execute(
                "DELETE FROM guardian_settings WHERE guardian_id = ?",
                (guardian_id,),
            )
            connection.execute(
                "DELETE FROM guardian_sessions WHERE guardian_id = ?",
                (guardian_id,),
            )
            connection.execute(
                "DELETE FROM guardians WHERE id = ?",
                (guardian_id,),
            )

    def get_settings(self, guardian_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT daily_book_limit, daily_screen_minutes,
                       bedtime_start, timezone
                FROM guardian_settings WHERE guardian_id = ?
                """,
                (guardian_id,),
            ).fetchone()
        if row is None:
            raise AccountError("保護者設定が見つかりません")
        settings = dict(row)
        settings["daily_book_limit"] = min(settings["daily_book_limit"], self.MAX_DAILY_BOOKS)
        return settings

    # ベータ中の上限。声のAIは1日100回までで、1家庭が使い切るとほかの家庭が困るため（D-14）
    MAX_DAILY_BOOKS = 3
    # 寝る前は、昼の冊数とは別に1冊。昼に使い切っても、夜に行き止まりにしない（D-21）
    NIGHT_BOOKS = 1

    def update_settings(
        self,
        guardian_id: str,
        *,
        daily_book_limit: int,
        daily_screen_minutes: int,
        bedtime_start: str,
        timezone: str,
    ) -> dict[str, Any]:
        if not 1 <= daily_book_limit <= self.MAX_DAILY_BOOKS:
            raise ValueError(f"昼の冊数は1〜{self.MAX_DAILY_BOOKS}冊で設定してください")
        if not 5 <= daily_screen_minutes <= 120:
            raise ValueError("画面時間は5〜120分で設定してください")
        if not self.TIME_PATTERN.match(bedtime_start):
            raise ValueError("寝る前モード開始時刻はHH:MM形式で指定してください")
        try:
            ZoneInfo(timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("有効なタイムゾーンを指定してください") from exc
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE guardian_settings
                SET daily_book_limit = ?, daily_screen_minutes = ?,
                    bedtime_start = ?, timezone = ?, updated_at = ?
                WHERE guardian_id = ?
                """,
                (
                    daily_book_limit,
                    daily_screen_minutes,
                    bedtime_start,
                    timezone,
                    self._iso(self._now()),
                    guardian_id,
                ),
            )
        return self.get_settings(guardian_id)

    def _local_date(self, settings: dict[str, Any], *, night: bool = False) -> str:
        now = self._now().astimezone(ZoneInfo(settings["timezone"]))
        if night:  # 寝る前は朝6時まで続く。0時を過ぎても、前の晩の1冊として数える
            now = now.replace(tzinfo=None) - timedelta(hours=6)
        return now.date().isoformat()

    def get_usage(self, guardian_id: str) -> dict[str, Any]:
        settings = self.get_settings(guardian_id)
        local_date = self._local_date(settings)
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT books_created, screen_seconds FROM daily_usage
                WHERE guardian_id = ? AND local_date = ?
                """,
                (guardian_id, local_date),
            ).fetchone()
            night_row = connection.execute(
                """
                SELECT night_books FROM daily_usage
                WHERE guardian_id = ? AND local_date = ?
                """,
                (guardian_id, self._local_date(settings, night=True)),
            ).fetchone()
        night_books = night_row["night_books"] if night_row else 0
        usage = dict(row) if row else {"books_created": 0, "screen_seconds": 0}
        return {
            **usage,
            "local_date": local_date,
            "daily_book_limit": settings["daily_book_limit"],
            "daily_screen_minutes": settings["daily_screen_minutes"],
            "books_remaining": max(
                0, settings["daily_book_limit"] - usage["books_created"]
            ),
            "night_books_created": night_books,
            "night_book_limit": self.NIGHT_BOOKS,
            "night_books_remaining": max(0, self.NIGHT_BOOKS - night_books),
            "screen_seconds_remaining": max(
                0,
                settings["daily_screen_minutes"] * 60
                - usage["screen_seconds"],
            ),
        }

    def assert_usage_allowed(
        self, guardian_id: str, *, night: bool = False
    ) -> dict[str, Any]:
        usage = self.get_usage(guardian_id)
        if night:  # 画面は伏せて聞くので、画面の時間では断らない
            if usage["night_books_remaining"] <= 0:
                raise UsageLimitError(
                    "寝る前の1冊は作りました。続きはまた明日にしましょう"
                )
            return usage
        if usage["books_remaining"] <= 0:
            raise UsageLimitError(
                "今日の絵本冊数に達しました。続きはまた明日にしましょう"
            )
        if usage["screen_seconds_remaining"] <= 0:
            raise UsageLimitError(
                "今日の画面時間に達しました。スマホを置いて過ごしましょう"
            )
        return usage

    def increment_book(self, guardian_id: str, *, night: bool = False) -> dict[str, Any]:
        settings = self.get_settings(guardian_id)
        local_date = self._local_date(settings, night=night)
        now = self._iso(self._now())
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO daily_usage (
                    guardian_id, local_date, books_created, night_books,
                    screen_seconds, updated_at
                ) VALUES (?, ?, ?, ?, 0, ?)
                ON CONFLICT(guardian_id, local_date) DO UPDATE SET
                    books_created = books_created + excluded.books_created,
                    night_books = night_books + excluded.night_books,
                    updated_at = excluded.updated_at
                """,
                (guardian_id, local_date, int(not night), int(night), now),
            )
        return self.get_usage(guardian_id)

    def add_screen_seconds(
        self, guardian_id: str, seconds: int
    ) -> dict[str, Any]:
        if not 0 <= seconds <= 600:
            raise ValueError("一度に記録できる画面時間は0〜600秒です")
        settings = self.get_settings(guardian_id)
        local_date = self._local_date(settings)
        now = self._iso(self._now())
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO daily_usage (
                    guardian_id, local_date, books_created,
                    screen_seconds, updated_at
                ) VALUES (?, ?, 0, ?, ?)
                ON CONFLICT(guardian_id, local_date) DO UPDATE SET
                    screen_seconds = screen_seconds + excluded.screen_seconds,
                    updated_at = excluded.updated_at
                """,
                (guardian_id, local_date, seconds, now),
            )
        return self.get_usage(guardian_id)


__all__ = [
    "AccountConflictError",
    "AccountError",
    "AccountService",
    "AuthenticationError",
    "BetaInviteError",
    "UsageLimitError",
]
