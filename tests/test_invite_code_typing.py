"""招待コードは、打ち方が少しちがっても通る。ちがうコードは通さない。"""

import pytest

from app.services.account_service import AccountService, BetaInviteError

CODE = "BETA-A0B1C2-D3E4F5"


@pytest.mark.parametrize("typed", [
    CODE, CODE.lower(), f" {CODE}\n", CODE.replace("-", ""), CODE.replace("-", " - "),
    CODE.replace("-", "ー"), CODE.replace("-", "–"), CODE.replace("-", "−"),
    "ＢＥＴＡ－Ａ０Ｂ１Ｃ２－Ｄ３Ｅ４Ｆ５", "BETA-AOBIC2-D3E4F5", f"Code:       {CODE}",
])
def test_typing_differences_are_accepted(tmp_path, typed):
    service = AccountService(tmp_path / "app.db", require_invite=True)
    service.create_invite(label="t", code=CODE)
    guardian, _ = service.register("a@example.com", "password-1234", invite_code=typed, terms_version="v")
    assert guardian["id"]
    with pytest.raises(BetaInviteError, match="使用上限"):  # 1回だけの決まりは変わらない
        service.register("b@example.com", "password-1234", invite_code=typed, terms_version="v")


@pytest.mark.parametrize("typed", ["BETA-A0B1C2-D3E4F6", "A0B1C2-D3E4F5", "BETA-A0B1C2", "", "ー"])
def test_wrong_codes_are_rejected(tmp_path, typed):
    service = AccountService(tmp_path / "app.db", require_invite=True)
    service.create_invite(label="t", code=CODE)
    with pytest.raises(BetaInviteError):
        service.register("a@example.com", "password-1234", invite_code=typed, terms_version="v")


def test_codes_issued_before_this_change_still_match():
    import hashlib
    assert AccountService._invite_hash(CODE) == hashlib.sha256(CODE.encode()).hexdigest()
    assert AccountService._invite_hash("family-01") == hashlib.sha256(b"FAMILY-01").hexdigest()
