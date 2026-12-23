from pathlib import Path

import pytest

from app.services.account_service import (
    AccountConflictError,
    AccountService,
    AuthenticationError,
    BetaInviteError,
    UsageLimitError,
)


@pytest.fixture
def account_service(tmp_path: Path) -> AccountService:
    return AccountService(tmp_path / "app.db")


def test_register_login_settings_and_logout(
    account_service: AccountService,
) -> None:
    guardian, token = account_service.register(
        "Parent@Example.com", "long-password"
    )
    assert guardian["email"] == "parent@example.com"
    assert account_service.authenticate(token)["id"] == guardian["id"]

    with pytest.raises(AccountConflictError):
        account_service.register("parent@example.com", "other-password")

    settings = account_service.update_settings(
        guardian["id"],
        daily_book_limit=2,
        daily_screen_minutes=15,
        bedtime_start="19:30",
        timezone="Asia/Tokyo",
    )
    assert settings["daily_book_limit"] == 2
    assert settings["bedtime_start"] == "19:30"

    logged_in, second_token = account_service.login(
        "parent@example.com", "long-password"
    )
    assert logged_in["id"] == guardian["id"]
    account_service.logout(second_token)
    with pytest.raises(AuthenticationError):
        account_service.authenticate(second_token)

    account_service.verify_password(guardian["id"], "long-password")
    account_service.delete_account(guardian["id"])
    with pytest.raises(AuthenticationError):
        account_service.authenticate(token)


def test_daily_limits_are_enforced(account_service: AccountService) -> None:
    guardian, _ = account_service.register(
        "limit@example.com", "long-password"
    )
    account_service.update_settings(
        guardian["id"],
        daily_book_limit=1,
        daily_screen_minutes=5,
        bedtime_start="20:00",
        timezone="Asia/Tokyo",
    )

    account_service.assert_usage_allowed(guardian["id"])
    account_service.increment_book(guardian["id"])
    with pytest.raises(UsageLimitError, match="冊数"):
        account_service.assert_usage_allowed(guardian["id"])


def test_screen_time_limit_is_enforced(
    account_service: AccountService,
) -> None:
    guardian, _ = account_service.register(
        "screen@example.com", "long-password"
    )
    account_service.update_settings(
        guardian["id"],
        daily_book_limit=3,
        daily_screen_minutes=5,
        bedtime_start="20:00",
        timezone="Asia/Tokyo",
    )

    account_service.add_screen_seconds(guardian["id"], 300)
    with pytest.raises(UsageLimitError, match="画面時間"):
        account_service.assert_usage_allowed(guardian["id"])


def test_private_beta_invite_is_required_and_consumed(tmp_path: Path) -> None:
    service = AccountService(tmp_path / "invite.db", require_invite=True)
    invite = service.create_invite(
        label="family-01",
        max_uses=1,
        expires_days=7,
        code="BETA-TEST-FAMILY",
    )

    with pytest.raises(BetaInviteError, match="招待コード"):
        service.register("first@example.com", "long-password")

    guardian, _ = service.register(
        "first@example.com",
        "long-password",
        invite_code=invite["code"].lower(),
        terms_version="beta-test-v1",
    )
    assert guardian["email"] == "first@example.com"

    with pytest.raises(BetaInviteError, match="使用上限"):
        service.register(
            "second@example.com",
            "long-password",
            invite_code=invite["code"],
            terms_version="beta-test-v1",
        )


def test_bedtime_has_its_own_book(account_service: AccountService, monkeypatch) -> None:
    """昼の冊数と画面の時間を使い切っても、寝る前の1冊は作れる（D-21）。"""
    from datetime import datetime, timedelta, timezone

    guardian, _ = account_service.register("night@example.com", "long-password")
    gid = guardian["id"]

    def at(day: int, hour: int) -> None:  # 日本時間
        moment = datetime(2026, 12, day, hour, tzinfo=timezone.utc) - timedelta(hours=9)
        monkeypatch.setattr(account_service, "_now", lambda: moment)

    at(22, 15)
    for _ in range(3):
        account_service.increment_book(gid)
    for _ in range(2):
        account_service.add_screen_seconds(gid, 600)
    with pytest.raises(UsageLimitError):
        account_service.assert_usage_allowed(gid)

    at(22, 21)
    account_service.assert_usage_allowed(gid, night=True)
    at(23, 0)  # 0時を過ぎても、前の晩の1冊
    usage = account_service.increment_book(gid, night=True)
    assert usage["night_books_remaining"] == 0
    assert usage["books_remaining"] == 3  # 新しい日の昼の分は減らない
    with pytest.raises(UsageLimitError, match="寝る前"):
        account_service.assert_usage_allowed(gid, night=True)

    at(23, 21)  # 次の晩は、また1冊
    account_service.assert_usage_allowed(gid, night=True)


def test_old_database_gets_night_books(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "old.db"
    AccountService(path)
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE daily_usage DROP COLUMN night_books")
    service = AccountService(path)
    guardian, _ = service.register("old@example.com", "long-password")
    assert service.increment_book(guardian["id"], night=True)["night_books_created"] == 1
