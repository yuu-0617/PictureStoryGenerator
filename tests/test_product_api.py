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
        child_avoid: str = "",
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
            "scenes": [
                {"text": f"{child_name}の雲は{child_reply}。", "focus": "くも"},
                {"text": "おしまい。", "focus": "ぜんたい"},
            ],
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
        today_note: str = "",
    ) -> dict:
        self.last_profile = {"age": child_age, "avoid": child_avoid}
        self.ending_notes = [*getattr(self, "ending_notes", []), today_note]
        self.ending_calls = getattr(self, "ending_calls", 0) + 1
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

    spoken: list[tuple[str, str, str | None]] = []

    async def fake_synthesize(text: str, role: str, prefix: str, voice: str | None = None) -> str:
        spoken.append((prefix, text, voice))
        return f"/static/audio/{prefix}.wav"

    async def fake_combine(*audio_urls: str) -> str:
        # 紙芝居: 場面2つ → (場面をつないだ声＋セリフ) ／ 結末: 前の声＋結末の2つ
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
    client.__enter__()  # 先に作る結末（裏の処理）を同じ動きの中で待てるようにする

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

    # 昼に使い切ると昼は断るが、寝る前の1冊は別に作れる（D-21）
    with monkeypatch.context() as used_up:
        full = account_service.get_usage
        used_up.setattr(account_service, "get_usage", lambda g: {
            **full(g), "books_remaining": 0, "screen_seconds_remaining": 0})
        for mode, expected in (("day", 429), ("bedtime", 200)):
            assert client.post(
                "/api/v1/analyze-picture",
                data={"consent_id": consent_id, "child_age": "4", "experience_mode": mode},
                files={"file": ("picture.png", png_bytes(), "image/png")},
            ).status_code == expected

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
            "focus_labels": ["くも"],
            "voice": "Achernar",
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
        "focus_labels": ["くも"],
    }
    # 紙芝居: 場面ごとの文・寄せ先・声と、題名・選ぶときの声
    story_json = story_response.json()
    assert [scene["focus"] for scene in story_json["scenes"]] == ["くも", "ぜんたい"]
    assert all(scene["audio_url"] == "/static/audio/scene.wav" for scene in story_json["scenes"])
    assert story_json["audio_url_title"] == "/static/audio/title.wav"
    assert story_json["audio_url_choices"] == "/static/audio/choices.wav"
    # セリフだけ、保護者が選んだキャラクターの声。語りはいつもの声
    voices = {prefix: voice for prefix, _, voice in spoken}
    assert voices["character"] == "Achernar"
    assert voices["scene"] is None
    # 「この子のこと」はAIに渡すだけで、サーバーのデータベースには残さない
    db_bytes = (tmp_path / "app.db").read_bytes()
    for secret in ("きょうりゅう", "おばけ", "あしたはえんそく"):
        assert secret.encode() not in db_bytes
    book_id = story_response.json()["book_id"]
    assert story_response.json()["experience_mode"] == "day"
    assert story_response.json()["audio_url_full"] == "/static/audio/full.wav"
    assert story_response.json()["choices"] == ["星へ進む", "月へ進む"]

    # 紙芝居が始まったら、2つの結末を先に作り始める
    prepare = client.post(
        "/api/v1/story/prepare-endings",
        json={"consent_id": consent_id, "book_id": book_id, "child_name": "そら",
              "child_age": 4, "child_avoid": "おばけ", "today_note": "このあとごはん"},
    )
    assert prepare.status_code == 202
    assert prepare.json() == {"preparing": 2}
    assert not [p for p, _, _ in spoken if p.startswith("ending")]  # 声は選んでから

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
    assert fake_ai.ending_notes == ["このあとごはん"] * 2  # 最後のひとことに使う
    assert ending_response.json()["selected_choice"] == "星へ進む"
    assert "星へ進む" in ending_response.json()["ending_text"]
    assert fake_ai.ending_calls == 2  # 先に作った分を使い、作り直していない
    assert not main._ending_tasks  # 選ばれなかった方も片づいた
    line_voice = client.post(
        "/api/v1/story/ending-voice", json={"consent_id": consent_id, "book_id": book_id}
    )
    assert line_voice.json() == {"audio_url_character": "/static/audio/ending_character.wav"}
    assert sorted(p for p, _, _ in spoken if p.startswith("ending")) == [
        "ending_character", "ending_narrator"]  # 選ばれた方の声だけ
    again = client.post(
        "/api/v1/story/prepare-endings",
        json={"consent_id": consent_id, "book_id": book_id},
    )
    assert again.json() == {"preparing": 0}  # 選んだあとは作らない

    books_response = client.get(
        "/api/v1/books", params={"consent_id": consent_id}
    )
    assert books_response.status_code == 200
    assert books_response.json()["books"][0]["id"] == book_id
    assert books_response.json()["books"][0]["child_display_name"] == "きみ"  # 呼び名は記録しない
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


def test_tales_shelf_react_and_childs_own_ending(tmp_path: Path, monkeypatch) -> None:
    service = ProductDataService(
        database_path=tmp_path / "app.db",
        media_root=tmp_path / "media",
        audio_root=tmp_path / "audio",
    )
    account_service = AccountService(database_path=tmp_path / "app.db")

    class FakeTaleAI:
        def tale_react(self, **kwargs):
            self.react = kwargs
            return {"reaction": "あかちゃん かも！", "speech": "赤ちゃんかも！"}

        def tale_ending(self, **kwargs):
            self.ending = kwargs
            return {
                "scenes": [{"text": "おにと おどった。", "speech": "鬼と踊った。"}],
                "next_prompt": "えを かこう。",
                "ai_mode": "gemini",
            }

    async def fake_synthesize(text, role, prefix, voice=None):
        return f"/static/audio/{prefix}-{text}.wav"

    fake_ai = FakeTaleAI()
    monkeypatch.setattr(main, "product_data_service", service)
    monkeypatch.setattr(main, "account_service", account_service)
    monkeypatch.setattr(main, "multimodal_service", fake_ai)
    monkeypatch.setattr(main, "_synthesize", fake_synthesize)
    monkeypatch.setattr(main, "COOKIE_SECURE", False)
    client = TestClient(main.app)
    client.post("/api/v1/auth/register", json={
        "email": "tale@example.com", "password": "long-password",
        "terms_accepted": True, "terms_version": main.BETA_TERMS_VERSION,
    })
    consent_id = client.post("/api/v1/consents", json={
        "guardian_confirmed": True, "policy_version": "test-v1", "purposes": ["絵本生成"],
    }).json()["consent_id"]

    # 問いかけのある場面（ももを きったら…）だけ受け付ける
    momo = main.TALES["momotaro"]
    ask_index = next(i for i, s in enumerate(momo["scenes"]) if "ask" in s)
    react = client.post("/api/v1/tales/react", json={
        "consent_id": consent_id, "tale_id": "momotaro", "scene_index": ask_index, "answer": "あかちゃん",
    })
    assert react.status_code == 200
    assert react.json()["speech"] == "赤ちゃんかも！"
    assert fake_ai.react["question"] == momo["scenes"][ask_index]["ask"]["question"]
    assert client.post("/api/v1/tales/react", json={
        "consent_id": consent_id, "tale_id": "momotaro", "scene_index": 0, "answer": "x",
    }).status_code == 422
    assert client.post("/api/v1/tales/react", json={
        "consent_id": consent_id, "tale_id": "nai", "scene_index": 0,
    }).status_code == 404

    ending = client.post("/api/v1/tales/ending", json={
        "consent_id": consent_id, "tale_id": "momotaro", "answer": "おにと おどる",
        "predictions": [{"question": "q", "answer": "あかちゃん"}],
    })
    assert ending.status_code == 200
    assert ending.json()["scenes"] == [{"text": "おにと おどった。", "audio_url": "/static/audio/tale-鬼と踊った。.wav"}]
    assert fake_ai.ending["setup"] == momo["finale"]["setup"]
    # 1冊として数える
    assert client.get("/api/v1/usage/today").json()["books_created"] == 1


def test_tales_files_are_complete():
    import json

    root = Path(main.STATIC_DIR) / "tales"
    data = json.loads((root / "tales.json").read_text(encoding="utf-8"))
    assert len(data["tales"]) >= 6
    for tale in data["tales"]:
        assert tale["finale"]["question"] and tale["finale"]["speech"] and tale["ending"]
        for scene in tale["scenes"] + tale["ending"]:
            assert scene["text"] and scene["speech"] and scene["image"]


def test_bedtime_story_does_not_make_unused_title_voice(tmp_path: Path, monkeypatch) -> None:
    """寝る前は題名の声を流さないので作らない。声の並びもずれない（2026-12-22）。"""
    import asyncio

    made: list[str] = []

    async def fake_synthesize(text, role, prefix, voice=None):
        made.append(prefix)
        return f"/static/audio/{prefix}{len(made)}.wav"

    async def fake_combine(*urls):
        return "+".join(Path(u).stem for u in urls) + ".wav"

    monkeypatch.setattr(main, "_synthesize", fake_synthesize)
    monkeypatch.setattr(main, "_combine_story_audio", fake_combine)
    monkeypatch.setattr(main, "multimodal_service", FakeMultimodalService())
    monkeypatch.setattr(main.product_data_service, "require_active_consent", lambda *a: None)
    monkeypatch.setattr(main.product_data_service, "save_story", lambda **k: "book")
    monkeypatch.setattr(main.account_service, "increment_book", lambda *a, **k: None)
    monkeypatch.setattr(main.account_service, "get_usage", lambda *a: {"books_remaining": 1, "night_books_remaining": 1})

    def make(mode):
        made.clear()
        return asyncio.run(main._create_story(main.StoryRequest(
            consent_id="c", analysis_id="a", image_description="くも", child_reply="そら",
            child_name="はる", experience_mode=mode), {"id": "g"}))

    night = make("bedtime")
    assert made == ["character", "scene", "scene"]
    assert night.audio_url_title is None and night.audio_url_choices is None
    assert "scene2" in night.audio_url_full and "character1" in night.audio_url_full

    day = make("day")
    assert sorted(made) == ["character", "choices", "scene", "scene", "title"]
    assert "title" in day.audio_url_title and "choices" in day.audio_url_choices


def _run_ending(tmp_path, monkeypatch, *, delete_before_line: bool):
    """語りはすぐでき、セリフは gate が開くまでできない、という順番で結末を作る。"""
    import asyncio
    import wave

    audio = tmp_path / "audio"
    audio.mkdir()
    service = ProductDataService(
        database_path=tmp_path / "app.db", media_root=tmp_path / "media", audio_root=audio
    )

    def wav(name):
        with wave.open(str(audio / name), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(24000)
            out.writeframes(b"\x00\x00" * 240)
        return f"/static/audio/{name}"

    consent_id = service.create_consent(
        guardian_id="g", guardian_confirmed=True, policy_version="t", purposes=["絵本"]
    )["consent_id"]
    analysis_id = service.save_analysis(
        guardian_id="g", consent_id=consent_id, image_bytes=b"x", media_type="image/png",
        result={"image_description": "くも", "question": "どこ？"},
    )
    book_id = service.save_story(
        guardian_id="g", consent_id=consent_id, analysis_id=analysis_id,
        child_display_name="はる", experience_mode="day", child_reply="そら",
        story={"title": "くも", "narration": "くも。", "character_line": "いこう。",
               "next_question": "", "choices": ["星へ進む", "月へ進む"]},
        audio_url_narrator=wav("n.wav"), audio_url_character=wav("c.wav"),
        audio_url_full=wav("f.wav"), ai_provider="t", ai_model="t", tts_config={},
    )
    monkeypatch.setattr(main, "AUDIO_DIR", audio)
    monkeypatch.setattr(main, "product_data_service", service)
    monkeypatch.setattr(main, "multimodal_service", FakeMultimodalService())
    ids = {"consent_id": consent_id, "book_id": book_id}

    async def scenario():
        gate = asyncio.Event()

        async def fake_synthesize(text, role, prefix, voice=None):
            if role == "character":
                await gate.wait()
            return wav(f"{prefix}.wav")

        monkeypatch.setattr(main, "_synthesize", fake_synthesize)
        first = await asyncio.wait_for(main.continue_story(
            main.StoryContinuationRequest(
                **ids, selected_choice="星へ進む", child_name="はる"), {"id": "g"}), 5)
        assert first.audio_url_narrator.endswith("ending_narrator.wav")  # セリフを待たずに返る
        assert book_id in main._ending_voice_tasks
        if delete_before_line:
            service.delete_book(consent_id, book_id, "g")
            task = main._ending_voice_tasks[book_id]
            gate.set()
            return await task
        waiting = asyncio.create_task(
            main.ending_voice(main.EndingVoiceRequest(**ids), {"id": "g"}))
        await asyncio.sleep(0.05)
        assert not waiting.done()
        gate.set()
        return (await waiting)["audio_url_character"]

    result = asyncio.run(scenario())
    assert not main._ending_voice_tasks
    return result, audio, service, ids


def test_ending_starts_before_character_voice_is_ready(tmp_path, monkeypatch) -> None:
    url, audio, service, ids = _run_ending(tmp_path, monkeypatch, delete_before_line=False)
    assert url.endswith("ending_character.wav")
    book = service.get_book(ids["consent_id"], ids["book_id"], "g")
    assert book["ending_audio_url_character"] == url
    assert (audio / Path(book["ending_audio_url_full"]).name).exists()


def test_deleting_book_leaves_no_late_voice(tmp_path, monkeypatch) -> None:
    url, audio, _, _ = _run_ending(tmp_path, monkeypatch, delete_before_line=True)
    assert url is None
    assert list(audio.iterdir()) == []  # あとからできた声も残らない


def test_delete_all_removes_every_voice_and_limit_blocks_story(tmp_path, monkeypatch) -> None:
    """「すべて削除」で、場面・返事・昔話など、作品に記録されない声も残らない（2026-12-22）。"""
    audio = tmp_path / "audio"
    audio.mkdir()
    service = ProductDataService(
        database_path=tmp_path / "app.db", media_root=tmp_path / "media", audio_root=audio)
    accounts = AccountService(database_path=tmp_path / "app.db")

    class FakeTTS:
        role_voices = {"character": ("Puck", ""), "narrator": ("Sulafat", "")}
        engine_name = "fake"

        def generate_audio(self, text, path, role="default", voice=None):
            import wave
            with wave.open(str(path), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(24000)
                out.writeframes(b"\x00\x00" * 240)

    monkeypatch.setattr(main, "AUDIO_DIR", audio)
    monkeypatch.setattr(main, "product_data_service", service)
    monkeypatch.setattr(main, "account_service", accounts)
    monkeypatch.setattr(main, "multimodal_service", FakeMultimodalService())
    monkeypatch.setattr(main, "tts_service", FakeTTS())
    monkeypatch.setattr(main, "COOKIE_SECURE", False)

    def join(email):
        client = TestClient(main.app)
        assert client.post("/api/v1/auth/register", json={
            "email": email, "password": "long-password", "terms_accepted": True,
            "terms_version": main.BETA_TERMS_VERSION}).status_code == 201
        consent = client.post("/api/v1/consents", json={
            "guardian_confirmed": True, "policy_version": "t", "purposes": ["絵本"]}).json()
        return client, consent["consent_id"]

    def make_book(client, consent_id):
        analysis = client.post(
            "/api/v1/analyze-picture", data={"consent_id": consent_id, "with_audio": "false"},
            files={"file": ("a.png", png_bytes(), "image/png")}).json()
        return client.post("/api/v1/story", json={
            "consent_id": consent_id, "analysis_id": analysis["analysis_id"],
            "image_description": "くも", "child_reply": "そら", "child_name": "はる",
            "experience_mode": "day"})

    other, other_consent = join("other@example.com")
    assert make_book(other, other_consent).status_code == 200
    others = set(audio.iterdir())

    with join("me@example.com")[0] as client:
        consent_id = client.post("/api/v1/consents", json={
            "guardian_confirmed": True, "policy_version": "t", "purposes": ["絵本"]}
        ).json()["consent_id"]
        for _ in range(3):
            assert make_book(client, consent_id).status_code == 200
        # 写真の確認を通ったあとでも、お話づくりの側で4冊目を断る
        assert client.post("/api/v1/story", json={
            "consent_id": consent_id, "analysis_id": "x", "image_description": "くも",
            "child_reply": "そら", "child_name": "はる"}).status_code == 429
        client.post("/api/v1/tts/synthesize", json={"text": "しろい ねこ かあ", "role": "character"})
        assert len(set(audio.iterdir()) - others) > 20
        assert client.delete(f"/api/v1/consents/{consent_id}").status_code == 200
        assert set(audio.iterdir()) == others  # 自分の声は全部消え、ほかの家庭の声は残る


def test_sweep_removes_only_old_unused_voices(tmp_path) -> None:
    import os

    audio = tmp_path / "audio"
    audio.mkdir()
    service = ProductDataService(
        database_path=tmp_path / "app.db", media_root=tmp_path / "media", audio_root=audio)
    old, new, other = f"scene_{'a' * 32}.wav", f"scene_{'b' * 32}.wav", "keep.wav"
    used = f"full_story_{'c' * 32}.wav"
    for name in (old, new, other, used):
        (audio / name).write_bytes(b"x")
        if name != new:
            os.utime(audio / name, (0, 0))
    consent_id = service.create_consent(
        guardian_id="g", guardian_confirmed=True, policy_version="t", purposes=["絵本"])["consent_id"]
    analysis_id = service.save_analysis(
        guardian_id="g", consent_id=consent_id, image_bytes=b"x", media_type="image/png",
        result={"image_description": "くも", "question": "どこ？"})
    service.save_story(
        guardian_id="g", consent_id=consent_id, analysis_id=analysis_id, child_display_name="は",
        experience_mode="bedtime", child_reply="そ",
        story={"title": "く", "narration": "く", "character_line": "い", "next_question": "", "choices": []},
        audio_url_narrator=None, audio_url_character=None, audio_url_full=f"/generated/audio/{used}",
        ai_provider="t", ai_model="t", tts_config={})
    assert service.sweep_audio() == 1
    assert {p.name for p in audio.iterdir()} == {new, other, used}


def test_voice_file_opens_only_for_its_family(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    service = ProductDataService(
        database_path=tmp_path / "app.db", media_root=tmp_path / "media", audio_root=audio
    )
    monkeypatch.setattr(main, "product_data_service", service)
    monkeypatch.setattr(main, "account_service", AccountService(database_path=tmp_path / "app.db"))
    monkeypatch.setattr(main, "AUDIO_DIR", audio)
    monkeypatch.setattr(main, "COOKIE_SECURE", False)
    name = "scene_" + "a" * 32 + ".wav"
    url = f"{main.AUDIO_URL_PREFIX}/{name}"
    (audio / name).write_bytes(b"0123456789")

    def family(email: str) -> TestClient:
        client = TestClient(main.app)
        assert client.post("/api/v1/auth/register", json={
            "email": email, "password": "long-password",
            "terms_accepted": True, "terms_version": main.BETA_TERMS_VERSION,
        }).status_code == 201
        return client

    mine, other = family("a@example.com"), family("b@example.com")
    service.record_audio(mine.get("/api/v1/auth/me").json()["guardian"]["id"], url)

    assert mine.get(url).content == b"0123456789"
    # iPhone は、声を少しずつ（Range で）取りに来る
    part = mine.get(url, headers={"Range": "bytes=2-4"})
    assert part.status_code == 206 and part.content == b"234"
    assert mine.head(url).status_code == 200
    assert other.get(url).status_code == 404
    assert TestClient(main.app).get(url).status_code == 401
    # 用意してある声や画面は、ログインしていなくても開ける
    assert TestClient(main.app).get("/static/app.html").status_code == 200
