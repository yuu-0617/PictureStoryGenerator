from types import SimpleNamespace

from app.services.multimodal_service import MultimodalAIService


class FakeResponses:
    def __init__(self) -> None:
        self.calls = []
        self.outputs = [
            {
                "image_description": "青い空に赤い車が描かれている。",
                "objects": ["空", "車"],
                "mood": "楽しい",
                "question": "この車はどこへ行くの？",
            },
            {
                "title": "くるまのたび",
                "narration": "赤い車は山へ向かいました。",
                "character_line": "いっしょに行こう！",
                "next_question": "次は何を描こうか？",
                "choices": ["森へ行く", "川へ行く"],
            },
        ]

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=__import__("json").dumps(self.outputs.pop(0)))


class FakeClient:
    def __init__(self) -> None:
        self.models = FakeResponses()


def test_live_multimodal_flow_uses_image_and_child_reply():
    client = FakeClient()
    service = MultimodalAIService(client=client)

    analysis = service.analyze_picture(b"image", "image/png", "ゆい")
    story = service.generate_story(
        analysis["image_description"], "山へ行く", "ゆい", "bedtime"
    )

    assert analysis["ai_mode"] == "gemini"
    assert story["title"] == "くるまのたび"
    assert story["choices"] == ["森へ行く", "川へ行く"]
    image_content = client.models.calls[0]["contents"]
    assert image_content[0].inline_data.mime_type == "image/png"
    assert "山へ行く" in client.models.calls[1]["contents"]
    assert "就寝前" in client.models.calls[1]["contents"]


def test_without_api_key_returns_explicit_demo_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    service = MultimodalAIService()

    result = service.analyze_picture(b"image", "image/png")

    assert service.health()["status"] == "setup_required"
    assert result["ai_mode"] == "demo_fallback"


def test_bedtime_fallback_ends_with_screen_off_activity(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    service = MultimodalAIService()

    result = service.generate_story("月の絵", "眠る", experience_mode="bedtime")

    assert "おやすみ" in result["title"]
    assert "画面を閉じて" in result["next_question"]
