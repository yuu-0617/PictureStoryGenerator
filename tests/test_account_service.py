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
