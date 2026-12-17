from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.services.account_service import AccountService
from app.services.product_data_service import ProductDataService


class FakeMultimodalService:
    model = "test-gemini"

    def __init__(self) -> None:
        self.last_profile: dict = {}

    def analyze_picture(
        self,
        image_bytes: bytes,
        media_type: str,
        child_name: str,
        *,
        child_age: int | None = None,
    ) -> dict:
        self.last_profile = {"analyze_age": child_age}
        assert image_bytes
        assert media_type == "image/png"
        return {
            "image_description": "青い空と白い雲",
            "objects": ["空", "雲"],
            "mood": "明るい",
            "question": f"{child_name}、雲はどこへ行くの？",
            "ai_mode": "gemini",
        }

    def generate_story(
        self,
        image_description: str,
        child_reply: str,
        child_name: str,
        experience_mode: str = "day",
        **profile,
    ) -> dict:
        assert experience_mode in {"day", "bedtime"}
        self.last_profile = profile
        return {
            "title": "雲の旅",
            "narration": f"{child_name}の雲は{child_reply}。",
            "character_line": "いっしょに行こう。",
            "next_question": "次は何を描く？",
            "choices": ["星へ進む", "月へ進む"],
            "ai_mode": "gemini",
        }

    def chat_turn(self, **kwargs) -> dict:
        self.last_chat = kwargs
        return {"reaction": "いいね！", "next_question": "なにいろ？", "done": False, "ai_mode": "gemini"}

    def continue_story(
        self,
        *,
        title: str,
        story_text: str,
        selected_choice: str,
        child_name: str,
        child_age: int | None = None,
        child_avoid: str = "",
    ) -> dict:
        self.last_profile = {"age": child_age, "avoid": child_avoid}
        assert title and story_text and child_name
        return {
            "narration": f"{selected_choice}と、物語は笑顔で終わりました。",
            "character_line": "選んでくれてありがとう！",
            "next_question": "選んだ場面を絵に描こう。",
            "ai_mode": "gemini",
        }


def png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (4, 4), "blue").save(buffer, format="PNG")
    return buffer.getvalue()


def test_consent_analyze_story_list_and_delete(
    tmp_path: Path, monkeypatch
) -> None:
    service = ProductDataService(
        database_path=tmp_path / "app.db",
        media_root=tmp_path / "media",
        audio_root=tmp_path / "audio",
    )
    account_service = AccountService(database_path=tmp_path / "app.db")

    async def fake_synthesize(text: str, role: str, prefix: str) -> str:
        del text, role
        return f"/static/audio/{prefix}.wav"

    async def fake_combine(*audio_urls: str) -> str:
        assert len(audio_urls) in {2, 4}
        assert all(audio_urls)
        return "/static/audio/full.wav"

    monkeypatch.setattr(main, "product_data_service", service)
    monkeypatch.setattr(main, "account_service", account_service)
    fake_ai = FakeMultimodalService()
    monkeypatch.setattr(main, "multimodal_service", fake_ai)
    monkeypatch.setattr(main, "_synthesize", fake_synthesize)
    monkeypatch.setattr(main, "_combine_story_audio", fake_combine)
    monkeypatch.setattr(main, "COOKIE_SECURE", False)
    client = TestClient(main.app)

    assert client.get("/api/v1/auth/me").status_code == 401
    register_response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "parent@example.com",
            "password": "long-password",
            "terms_accepted": True,
            "terms_version": main.BETA_TERMS_VERSION,
        },
    )
    assert register_response.status_code == 201
    assert register_response.json()["usage"]["books_remaining"] == 3

    rejected = client.post(
        "/api/v1/consents",
        json={
            "guardian_confirmed": False,
            "policy_version": "test-v1",
            "purposes": ["絵本生成"],
        },
    )
    assert rejected.status_code == 422

    consent_response = client.post(
        "/api/v1/consents",
        json={
            "guardian_confirmed": True,
            "policy_version": "test-v1",
            "purposes": ["絵本生成", "作品保存"],
        },
    )
    assert consent_response.status_code == 201
    consent_id = consent_response.json()["consent_id"]

    analysis_response = client.post(
        "/api/v1/analyze-picture",
        data={"child_name": "そら", "consent_id": consent_id, "child_age": "4"},
        files={"file": ("picture.png", png_bytes(), "image/png")},
    )
    assert analysis_response.status_code == 200
    analysis = analysis_response.json()
    assert analysis["analysis_id"]
    assert fake_ai.last_profile == {"analyze_age": 4}

    chat = client.post(
        "/api/v1/chat/turn",
        json={
            "consent_id": consent_id,
            "analysis_id": analysis["analysis_id"],
            "image_description": analysis["image_description"],
            "history": [{"ai": "雲はどこへ行くの？", "child": "ほし"}],
            "child_name": "そら",
            "child_age": 4,
            "child_avoid": "おばけ",
        },
    )
    assert chat.status_code == 200
    assert chat.json()["done"] is False
    assert "audio_url" not in chat.json()  # 声は別に頼む
    assert fake_ai.last_chat["max_turns"] == 3
    assert fake_ai.last_chat["child_avoid"] == "おばけ"

    too_many = client.post(
        "/api/v1/chat/turn",
        json={
            "consent_id": consent_id,
            "analysis_id": analysis["analysis_id"],
            "image_description": "x",
            "history": [{"ai": "a", "child": "b"}] * 4,
        },
    )
    assert too_many.status_code == 422  # 3往復まで

    too_old = client.post(
        "/api/v1/story",
        json={
            "consent_id": consent_id,
            "analysis_id": analysis["analysis_id"],
            "image_description": analysis["image_description"],
            "child_reply": "星へ行く",
            "child_age": 12,
        },
    )
    assert too_old.status_code == 422

    story_response = client.post(
        "/api/v1/story",
        json={
            "consent_id": consent_id,
            "analysis_id": analysis["analysis_id"],
            "image_description": analysis["image_description"],
            "child_reply": "星へ行く",
            "child_name": "そら",
            "experience_mode": "day",
            "child_age": 4,
            "child_likes": "きょうりゅう",
            "child_avoid": "おばけ",
            "today_note": "あしたはえんそく",
            "conversation": [
                {"ai": "どこへ いくの？", "child": "ほし"},
                {"ai": "あか と あお、どっち？", "child": "あお"},
            ],
        },
    )
    assert story_response.status_code == 200
    assert fake_ai.last_profile == {
        "child_age": 4,
        "child_likes": "きょうりゅう",
        "child_avoid": "おばけ",
        "today_note": "あしたはえんそく",
        "conversation": [
            {"ai": "どこへ いくの？", "child": "ほし"},
            {"ai": "あか と あお、どっち？", "child": "あお"},
        ],
    }
    # 「この子のこと」はAIに渡すだけで、サーバーのデータベースには残さない
    db_bytes = (tmp_path / "app.db").read_bytes()
    for secret in ("きょうりゅう", "おばけ", "あしたはえんそく"):
        assert secret.encode() not in db_bytes
    book_id = story_response.json()["book_id"]
    assert story_response.json()["experience_mode"] == "day"
    assert story_response.json()["audio_url_full"] == "/static/audio/full.wav"
    assert story_response.json()["choices"] == ["星へ進む", "月へ進む"]

    ending_response = client.post(
        "/api/v1/story/continue",
        json={
            "consent_id": consent_id,
            "book_id": book_id,
            "selected_choice": "星へ進む",
            "child_name": "そら",
            "child_age": 4,
            "child_avoid": "おばけ",
        },
    )
    assert ending_response.status_code == 200
    assert fake_ai.last_profile == {"age": 4, "avoid": "おばけ"}
    assert ending_response.json()["selected_choice"] == "星へ進む"
    assert "星へ進む" in ending_response.json()["ending_text"]

    books_response = client.get(
        "/api/v1/books", params={"consent_id": consent_id}
    )
    assert books_response.status_code == 200
    assert books_response.json()["books"][0]["id"] == book_id
    assert books_response.json()["books"][0]["experience_mode"] == "day"

    delete_response = client.delete(
        f"/api/v1/books/{book_id}", params={"consent_id": consent_id}
    )
    assert delete_response.status_code == 200
    assert client.get(
        "/api/v1/books", params={"consent_id": consent_id}
    ).json()["books"] == []

    usage = client.get("/api/v1/usage/today").json()
    assert usage["books_created"] == 1

    delete_account = client.request(
        "DELETE",
        "/api/v1/auth/account",
        json={"password": "long-password"},
    )
    assert delete_account.status_code == 200
    assert client.get("/api/v1/auth/me").status_code == 401


def test_ai_failure_shows_plain_message(monkeypatch) -> None:
    from app.services.multimodal_service import MultimodalAIError

    def boom(*args, **kwargs):
        raise MultimodalAIError("Gemini APIの呼び出しに失敗しました: 401 key invalid")

    class Broken:
        model = "test"
        transcribe = staticmethod(boom)

    async def fake_guardian():
        return {"id": "g1", "email": "p@example.com"}

    monkeypatch.setattr(main, "multimodal_service", Broken())
    main.app.dependency_overrides[main.current_guardian] = fake_guardian
    try:
        client = TestClient(main.app)
        response = client.post(
            "/api/v1/transcribe",
            files={"file": ("a.webm", b"voice", "audio/webm")},
        )
    finally:
        main.app.dependency_overrides.clear()

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "Gemini" not in detail and "401" not in detail
    assert detail == main.FRIENDLY_LISTEN_ERROR
