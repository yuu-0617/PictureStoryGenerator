"""Local persistence for guardian consent, picture analyses, and storybooks."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


class ProductDataError(RuntimeError):
    """Base error for product data operations."""


class ConsentNotFoundError(ProductDataError):
    """Raised when consent is missing or has been withdrawn."""


class BookNotFoundError(ProductDataError):
    """Raised when a book does not exist for the supplied consent."""


class AnalysisNotFoundError(ProductDataError):
    """Raised when an analysis does not exist for the supplied consent."""


class ProductDataService:
    """Persist the minimum product data needed for a private family beta."""

    MEDIA_EXTENSIONS = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "image/gif": ".gif",
    }

    def __init__(
        self,
        database_path: Path,
        media_root: Path,
        audio_root: Path | None = None,
    ) -> None:
        self.database_path = Path(database_path)
        self.media_root = Path(media_root)
        self.audio_root = Path(audio_root) if audio_root else None
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.media_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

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
                CREATE TABLE IF NOT EXISTS consents (
                    id TEXT PRIMARY KEY,
                    guardian_id TEXT NOT NULL,
                    guardian_confirmed INTEGER NOT NULL CHECK (guardian_confirmed = 1),
                    policy_version TEXT NOT NULL,
                    purposes_json TEXT NOT NULL,
                    accepted_at TEXT NOT NULL,
                    withdrawn_at TEXT
                );

                -- 作った声のファイルと持ち主。子どもの言葉をくり返す声も含むので、
                -- 「すべて削除」で残らず消せるように、1つずつ覚えておく（D-14）
                CREATE TABLE IF NOT EXISTS audio_files (
                    name TEXT PRIMARY KEY,
                    guardian_id TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    consent_id TEXT NOT NULL REFERENCES consents(id),
                    image_path TEXT NOT NULL,
                    image_media_type TEXT NOT NULL,
                    image_description TEXT NOT NULL,
                    objects_json TEXT NOT NULL,
                    mood TEXT NOT NULL,
                    question TEXT NOT NULL,
                    question_audio_url TEXT,
                    ai_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS storybooks (
                    id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL REFERENCES analyses(id),
                    consent_id TEXT NOT NULL REFERENCES consents(id),
                    child_display_name TEXT NOT NULL,
                    experience_mode TEXT NOT NULL DEFAULT 'day',
                    child_reply TEXT NOT NULL,
                    title TEXT NOT NULL,
                    story_text TEXT NOT NULL,
                    character_line TEXT NOT NULL,
                    next_action_prompt TEXT,
                    choices_json TEXT NOT NULL DEFAULT '[]',
                    branch_choice TEXT,
                    ending_text TEXT,
                    ending_character_line TEXT,
                    ending_next_action_prompt TEXT,
                    ending_audio_url_narrator TEXT,
                    ending_audio_url_character TEXT,
                    ending_audio_url_full TEXT,
                    audio_url_narrator TEXT,
                    audio_url_character TEXT,
                    audio_url_full TEXT,
                    ai_provider TEXT NOT NULL,
                    ai_model TEXT NOT NULL,
                    tts_config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    deleted_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_analyses_consent
                    ON analyses(consent_id);
                CREATE INDEX IF NOT EXISTS idx_storybooks_consent
                    ON storybooks(consent_id, deleted_at, created_at);
                """
            )
            analysis_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(analyses)")
            }
            if "question_audio_url" not in analysis_columns:
                connection.execute(
                    "ALTER TABLE analyses ADD COLUMN question_audio_url TEXT"
                )
            consent_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(consents)")
            }
            if "guardian_id" not in consent_columns:
                connection.execute(
                    "ALTER TABLE consents ADD COLUMN guardian_id TEXT"
                )
            story_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(storybooks)")
            }
            if "experience_mode" not in story_columns:
                connection.execute(
                    "ALTER TABLE storybooks "
                    "ADD COLUMN experience_mode TEXT NOT NULL DEFAULT 'day'"
                )
            if "audio_url_full" not in story_columns:
                connection.execute(
                    "ALTER TABLE storybooks ADD COLUMN audio_url_full TEXT"
                )
            story_additions = {
                "choices_json": "TEXT NOT NULL DEFAULT '[]'",
                "branch_choice": "TEXT",
                "ending_text": "TEXT",
                "ending_character_line": "TEXT",
                "ending_next_action_prompt": "TEXT",
                "ending_audio_url_narrator": "TEXT",
                "ending_audio_url_character": "TEXT",
                "ending_audio_url_full": "TEXT",
            }
            for column, declaration in story_additions.items():
                if column not in story_columns:
                    connection.execute(
                        f"ALTER TABLE storybooks ADD COLUMN {column} {declaration}"
                    )

    def create_consent(
        self,
        *,
        guardian_id: str,
        guardian_confirmed: bool,
        policy_version: str,
        purposes: list[str],
    ) -> dict[str, Any]:
        if not guardian_confirmed:
            raise ValueError("保護者の確認が必要です")
        clean_version = policy_version.strip()
        clean_purposes = [item.strip() for item in purposes if item.strip()]
        if not clean_version or not clean_purposes:
            raise ValueError("ポリシー版と利用目的が必要です")

        consent_id = uuid4().hex
        accepted_at = self._now()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO consents (
                    id, guardian_id, guardian_confirmed, policy_version,
                    purposes_json, accepted_at
                ) VALUES (?, ?, 1, ?, ?, ?)
                """,
                (
                    consent_id,
                    guardian_id,
                    clean_version,
                    json.dumps(clean_purposes, ensure_ascii=False),
                    accepted_at,
                ),
            )
        return {
            "consent_id": consent_id,
            "policy_version": clean_version,
            "purposes": clean_purposes,
            "accepted_at": accepted_at,
        }

    def require_active_consent(
        self, consent_id: str, guardian_id: str
    ) -> dict[str, Any]:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, policy_version, purposes_json, accepted_at
                FROM consents
                WHERE id = ? AND guardian_id = ? AND withdrawn_at IS NULL
                """,
                (consent_id, guardian_id),
            ).fetchone()
        if row is None:
            raise ConsentNotFoundError("有効な保護者同意が見つかりません")
        return {
            "consent_id": row["id"],
            "policy_version": row["policy_version"],
            "purposes": json.loads(row["purposes_json"]),
            "accepted_at": row["accepted_at"],
        }

    def save_analysis(
        self,
        *,
        guardian_id: str,
        consent_id: str,
        image_bytes: bytes,
        media_type: str,
        result: dict[str, Any],
    ) -> str:
        self.require_active_consent(consent_id, guardian_id)
        extension = self.MEDIA_EXTENSIONS.get(media_type)
        if extension is None:
            raise ValueError("保存できない画像形式です")

        analysis_id = uuid4().hex
        consent_media = self.media_root / consent_id
        consent_media.mkdir(parents=True, exist_ok=True)
        image_path = consent_media / f"{analysis_id}{extension}"
        image_path.write_bytes(image_bytes)

        try:
            with self._lock, self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO analyses (
                        id, consent_id, image_path, image_media_type,
                        image_description, objects_json, mood, question,
                        question_audio_url, ai_mode, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        analysis_id,
                        consent_id,
                        str(image_path.relative_to(self.media_root)),
                        media_type,
                        str(result["image_description"]),
                        json.dumps(result.get("objects", []), ensure_ascii=False),
                        str(result.get("mood", "")),
                        str(result["question"]),
                        result.get("audio_url"),
                        str(result.get("ai_mode", "unknown")),
                        self._now(),
                    ),
                )
        except Exception:
            image_path.unlink(missing_ok=True)
            raise
        return analysis_id

    def save_story(
        self,
        *,
        guardian_id: str,
        consent_id: str,
        analysis_id: str,
        child_display_name: str,
        experience_mode: str,
        child_reply: str,
        story: dict[str, Any],
        audio_url_narrator: str | None,
        audio_url_character: str | None,
        audio_url_full: str | None,
        ai_provider: str,
        ai_model: str,
        tts_config: dict[str, Any],
    ) -> str:
        self.require_active_consent(consent_id, guardian_id)
        book_id = uuid4().hex
        with self._lock, self._connect() as connection:
            analysis = connection.execute(
                "SELECT id FROM analyses WHERE id = ? AND consent_id = ?",
                (analysis_id, consent_id),
            ).fetchone()
            if analysis is None:
                raise ValueError("この同意に紐づく画像解析が見つかりません")
            connection.execute(
                """
                INSERT INTO storybooks (
                    id, analysis_id, consent_id, child_display_name,
                    experience_mode, child_reply, title, story_text, character_line,
                    next_action_prompt, choices_json, audio_url_narrator,
                    audio_url_character, audio_url_full, ai_provider, ai_model,
                    tts_config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    book_id,
                    analysis_id,
                    consent_id,
                    child_display_name.strip() or "きみ",
                    experience_mode,
                    child_reply,
                    story["title"],
                    story["narration"],
                    story["character_line"],
                    story.get("next_question"),
                    json.dumps(story.get("choices", []), ensure_ascii=False),
                    audio_url_narrator,
                    audio_url_character,
                    audio_url_full,
                    ai_provider,
                    ai_model,
                    json.dumps(tts_config, ensure_ascii=False),
                    self._now(),
                ),
            )
        return book_id

    def list_books(
        self, consent_id: str, guardian_id: str
    ) -> list[dict[str, Any]]:
        self.require_active_consent(consent_id, guardian_id)
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, analysis_id, title, child_display_name, experience_mode,
                       story_text, character_line, next_action_prompt,
                       choices_json, branch_choice, ending_text,
                       ending_character_line, ending_next_action_prompt,
                       audio_url_narrator, audio_url_character,
                       audio_url_full, ending_audio_url_full, created_at
                FROM storybooks
                WHERE consent_id = ? AND deleted_at IS NULL
                ORDER BY created_at DESC
                """,
                (consent_id,),
            ).fetchall()
        books: list[dict[str, Any]] = []
        for row in rows:
            book = dict(row)
            book["choices"] = json.loads(book.pop("choices_json"))
            books.append(book)
        return books

    def get_book(
        self, consent_id: str, book_id: str, guardian_id: str
    ) -> dict[str, Any]:
        self.require_active_consent(consent_id, guardian_id)
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM storybooks
                WHERE id = ? AND consent_id = ? AND deleted_at IS NULL
                """,
                (book_id, consent_id),
            ).fetchone()
        if row is None:
            raise BookNotFoundError("作品が見つかりません")
        book = dict(row)
        book["choices"] = json.loads(book.pop("choices_json"))
        return book

    def save_ending(
        self,
        *,
        guardian_id: str,
        consent_id: str,
        book_id: str,
        selected_choice: str,
        ending: dict[str, Any],
        audio_url_narrator: str,
    ) -> None:
        """結末を保存する。セリフの声はあとからできるので save_ending_voices で足す。"""
        book = self.get_book(consent_id, book_id, guardian_id)
        if selected_choice not in book["choices"]:
            raise ValueError("この作品にない選択肢です")
        if book.get("ending_text"):
            raise ValueError("この作品の選択はすでに確定しています")
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE storybooks
                SET branch_choice = ?, ending_text = ?,
                    ending_character_line = ?,
                    ending_next_action_prompt = ?,
                    ending_audio_url_narrator = ?
                WHERE id = ? AND consent_id = ? AND deleted_at IS NULL
                """,
                (
                    selected_choice,
                    ending["narration"],
                    ending["character_line"],
                    ending["next_question"],
                    audio_url_narrator,
                    book_id,
                    consent_id,
                ),
            )

    def save_ending_voices(
        self, *, consent_id: str, book_id: str, audio_url_character: str,
        audio_url_full: str | None,
    ) -> bool:
        """あとからできた声を足す。先に作品が消されていたら、声のファイルも消して False。"""
        with self._lock, self._connect() as connection:
            saved = connection.execute(
                """
                UPDATE storybooks
                SET ending_audio_url_character = ?, ending_audio_url_full = ?
                WHERE id = ? AND consent_id = ? AND deleted_at IS NULL
                """,
                (audio_url_character, audio_url_full, book_id, consent_id),
            ).rowcount > 0
            if not saved:
                self._delete_audio_urls([audio_url_character, audio_url_full])
        return saved

    def record_audio(self, guardian_id: str, url: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO audio_files (name, guardian_id) VALUES (?, ?)",
                (Path(url).name, guardian_id),
            )

    def owns_audio(self, guardian_id: str, name: str) -> bool:
        with self._lock, self._connect() as connection:
            return connection.execute(
                "SELECT 1 FROM audio_files WHERE name = ? AND guardian_id = ?", (name, guardian_id)
            ).fetchone() is not None

    def _delete_guardian_audio(self, connection: sqlite3.Connection, guardian_id: str) -> None:
        rows = connection.execute(
            "SELECT name FROM audio_files WHERE guardian_id = ?", (guardian_id,)
        ).fetchall()
        self._delete_audio_urls([row["name"] for row in rows])
        connection.execute("DELETE FROM audio_files WHERE guardian_id = ?", (guardian_id,))

    # 作った声のファイル名（種類_32けた.wav）。ほかのファイルには触らない
    GENERATED_AUDIO = re.compile(r"^[a-z_]+_[0-9a-f]{32}\.wav$")

    def sweep_audio(self, max_age_seconds: int = 24 * 3600) -> int:
        """保存した紙芝居で使っていない声（場面・題名・おしゃべり・昔話）を、1日で消す。"""
        if self.audio_root is None or not self.audio_root.is_dir():
            return 0
        columns = (
            "audio_url_narrator", "audio_url_character", "audio_url_full",
            "ending_audio_url_narrator", "ending_audio_url_character", "ending_audio_url_full",
        )
        limit = time.time() - max_age_seconds
        removed = 0
        with self._lock, self._connect() as connection:
            used = {
                Path(value).name
                for row in connection.execute(f"SELECT {', '.join(columns)} FROM storybooks")
                for value in row
                if value
            }
            used |= {
                Path(row[0]).name
                for row in connection.execute("SELECT question_audio_url FROM analyses")
                if row[0]
            }
            for path in self.audio_root.iterdir():
                if path.name in used or not self.GENERATED_AUDIO.match(path.name):
                    continue
                if path.stat().st_mtime < limit:
                    path.unlink(missing_ok=True)
                    connection.execute("DELETE FROM audio_files WHERE name = ?", (path.name,))
                    removed += 1
        return removed

    def _delete_unused_analyses(
        self, connection: sqlite3.Connection, consent_id: str
    ) -> None:
        rows = connection.execute(
            """
            SELECT analyses.id, analyses.image_path,
                   analyses.question_audio_url
            FROM analyses
            WHERE analyses.consent_id = ?
              AND NOT EXISTS (
                  SELECT 1 FROM storybooks
                  WHERE storybooks.analysis_id = analyses.id
                    AND storybooks.deleted_at IS NULL
              )
            """,
            (consent_id,),
        ).fetchall()
        for row in rows:
            self._delete_audio_urls([row["question_audio_url"]])
            path = (self.media_root / row["image_path"]).resolve()
            if row["image_path"] and self.media_root.resolve() in path.parents:
                path.unlink(missing_ok=True)
            connection.execute(
                """
                UPDATE analyses
                SET image_path = '', image_description = '', objects_json = '[]',
                    mood = '', question = '', question_audio_url = NULL
                WHERE id = ?
                """,
                (row["id"],),
            )

    def _delete_audio_urls(self, urls: list[str | None]) -> None:
        if self.audio_root is None:
            return
        root = self.audio_root.resolve()
        for url in urls:
            if not url:
                continue
            path = (root / Path(url).name).resolve()
            if root in path.parents:
                path.unlink(missing_ok=True)

    def delete_book(
        self, consent_id: str, book_id: str, guardian_id: str
    ) -> None:
        self.require_active_consent(consent_id, guardian_id)
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT audio_url_narrator, audio_url_character, audio_url_full,
                       ending_audio_url_narrator,
                       ending_audio_url_character, ending_audio_url_full
                FROM storybooks
                WHERE id = ? AND consent_id = ? AND deleted_at IS NULL
                """,
                (book_id, consent_id),
            ).fetchone()
            if row is None:
                raise BookNotFoundError("作品が見つかりません")
            self._delete_audio_urls(
                [
                    row["audio_url_narrator"],
                    row["audio_url_character"],
                    row["audio_url_full"],
                    row["ending_audio_url_narrator"],
                    row["ending_audio_url_character"],
                    row["ending_audio_url_full"],
                ]
            )
            connection.execute(
                """
                UPDATE storybooks
                SET child_display_name = '', child_reply = '', title = '',
                    story_text = '', character_line = '',
                    next_action_prompt = NULL, audio_url_narrator = NULL,
                    audio_url_character = NULL, audio_url_full = NULL,
                    choices_json = '[]', branch_choice = NULL,
                    ending_text = NULL, ending_character_line = NULL,
                    ending_next_action_prompt = NULL,
                    ending_audio_url_narrator = NULL,
                    ending_audio_url_character = NULL,
                    ending_audio_url_full = NULL,
                    tts_config_json = '{}',
                    deleted_at = ?
                WHERE id = ? AND consent_id = ?
                """,
                (self._now(), book_id, consent_id),
            )
            self._delete_unused_analyses(connection, consent_id)

    def delete_analysis(
        self, consent_id: str, analysis_id: str, guardian_id: str
    ) -> None:
        self.require_active_consent(consent_id, guardian_id)
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT id FROM analyses
                WHERE id = ? AND consent_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM storybooks
                      WHERE storybooks.analysis_id = analyses.id
                        AND storybooks.deleted_at IS NULL
                  )
                """,
                (analysis_id, consent_id),
            ).fetchone()
            if row is None:
                raise AnalysisNotFoundError(
                    "未完成の画像解析が見つかりません"
                )
            self._delete_unused_analyses(connection, consent_id)

    def withdraw_consent(self, consent_id: str, guardian_id: str) -> None:
        self.require_active_consent(consent_id, guardian_id)
        withdrawn_at = self._now()
        with self._lock, self._connect() as connection:
            audio_rows = connection.execute(
                """
                SELECT audio_url_narrator, audio_url_character, audio_url_full,
                       ending_audio_url_narrator,
                       ending_audio_url_character, ending_audio_url_full
                FROM storybooks
                WHERE consent_id = ? AND deleted_at IS NULL
                """,
                (consent_id,),
            ).fetchall()
            for row in audio_rows:
                self._delete_audio_urls(
                    [
                        row["audio_url_narrator"],
                        row["audio_url_character"],
                        row["audio_url_full"],
                        row["ending_audio_url_narrator"],
                        row["ending_audio_url_character"],
                        row["ending_audio_url_full"],
                    ]
                )
            connection.execute(
                "UPDATE consents SET withdrawn_at = ? WHERE id = ?",
                (withdrawn_at, consent_id),
            )
            connection.execute(
                """
                UPDATE storybooks
                SET child_display_name = '', child_reply = '', title = '',
                    story_text = '', character_line = '',
                    next_action_prompt = NULL, audio_url_narrator = NULL,
                    audio_url_character = NULL, audio_url_full = NULL,
                    choices_json = '[]', branch_choice = NULL,
                    ending_text = NULL, ending_character_line = NULL,
                    ending_next_action_prompt = NULL,
                    ending_audio_url_narrator = NULL,
                    ending_audio_url_character = NULL,
                    ending_audio_url_full = NULL,
                    tts_config_json = '{}',
                    deleted_at = COALESCE(deleted_at, ?)
                WHERE consent_id = ?
                """,
                (withdrawn_at, consent_id),
            )
            self._delete_unused_analyses(connection, consent_id)
            self._delete_guardian_audio(connection, guardian_id)

    def withdraw_all_for_guardian(self, guardian_id: str) -> None:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id FROM consents
                WHERE guardian_id = ? AND withdrawn_at IS NULL
                """,
                (guardian_id,),
            ).fetchall()
        for row in rows:
            self.withdraw_consent(row["id"], guardian_id)
        with self._lock, self._connect() as connection:
            self._delete_guardian_audio(connection, guardian_id)


__all__ = [
    "AnalysisNotFoundError",
    "BookNotFoundError",
    "ConsentNotFoundError",
    "ProductDataError",
    "ProductDataService",
]
