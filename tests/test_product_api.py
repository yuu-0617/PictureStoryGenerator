from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.services.account_service import AccountService
from app.services.product_data_service import ProductDataService


class FakeMultimodalService:
    model = "test-gemini"

    def analyze_picture(
        self, image_bytes: bytes, media_type: str, child_name: str
    ) -> dict:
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
    ) -> dict:
        assert experience_mode in {"day", "bedtime"}
        return {
            "title": "雲の旅",
            "narration": f"{child_name}の雲は{child_reply}。",
            "character_line": "いっしょに行こう。",
            "next_question": "次は何を描く？",
            "choices": ["星へ進む", "月へ進む"],
            "ai_mode": "gemini",
        }

    def continue_story(
        self,
        *,
        title: str,
        story_text: str,
        selected_choice: str,
        child_name: str,
    ) -> dict:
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
    monkeypatch.setattr(main, "multimodal_service", FakeMultimodalService())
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
        data={"child_name": "そら", "consent_id": consent_id},
        files={"file": ("picture.png", png_bytes(), "image/png")},
    )
    assert analysis_response.status_code == 200
    analysis = analysis_response.json()
    assert analysis["analysis_id"]

    story_response = client.post(
        "/api/v1/story",
        json={
            "consent_id": consent_id,
            "analysis_id": analysis["analysis_id"],
            "image_description": analysis["image_description"],
            "child_reply": "星へ行く",
            "child_name": "そら",
            "experience_mode": "day",
        },
    )
    assert story_response.status_code == 200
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
        },
    )
    assert ending_response.status_code == 200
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
