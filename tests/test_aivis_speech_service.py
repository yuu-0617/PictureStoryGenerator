import base64
from pathlib import Path
from types import SimpleNamespace
import wave

from app.services.tts_service import AivisSpeechService, GeminiTTSService


class FakeResponse:
    def __init__(self, payload=None, content=b"", text=""):
        self.payload = payload
        self.content = content
        self.text = text
        self.headers = {"content-type": "application/json"}

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.posts = []

    def get(self, url, timeout):
        if url.endswith("/version"):
            return FakeResponse(payload="1.2.0")
        return FakeResponse(
            payload=[
                {
                    "name": "まお",
                    "speaker_uuid": "narrator-uuid",
                    "styles": [
                        {"name": "おちつき", "id": 99},
                    ],
                },
                {
                    "name": "コハク",
                    "speaker_uuid": "test-uuid",
                    "styles": [
                        {"name": "ノーマル", "id": 100},
                        {"name": "あまあま", "id": 101},
                    ],
                }
            ]
        )

    def post(self, url, params, timeout, json=None):
        self.posts.append((url, params, json))
        if url.endswith("/audio_query"):
            return FakeResponse(payload={"speedScale": 1.0})
        return FakeResponse(content=b"RIFF" + bytes(40))


def test_resolves_roles_by_speaker_and_style_name():
    service = AivisSpeechService(session=FakeSession())

    assert service.resolve_style_id("narrator") == 99
    assert service.resolve_style_id("character") == 101


def test_generates_wav_file(tmp_path: Path):
    session = FakeSession()
    service = AivisSpeechService(session=session)
    destination = tmp_path / "audio" / "sample.wav"

    result = service.generate_audio("こんにちは", destination, "character")

    assert Path(result) == destination
    assert destination.read_bytes().startswith(b"RIFF")
    assert session.posts[0][1]["speaker"] == 101
    assert session.posts[1][1]["speaker"] == 101
    synthesis_query = session.posts[1][2]
    assert synthesis_query["speedScale"] == 1.0
    assert synthesis_query["pitchScale"] == 0.02
    assert synthesis_query["intonationScale"] == 1.15
    assert synthesis_query["tempoDynamicsScale"] == 1.10
    assert synthesis_query["pauseLengthScale"] == 1.05
    assert synthesis_query["postPhonemeLength"] == 0.20


def test_narrator_uses_calm_reading_profile(tmp_path: Path):
    session = FakeSession()
    service = AivisSpeechService(session=session)

    service.generate_audio("はじまりです。\nゆっくり聞いてね。", tmp_path / "narrator.wav", "narrator")

    assert session.posts[0][1]["text"] == "はじまりです。ゆっくり聞いてね。"
    synthesis_query = session.posts[1][2]
    assert synthesis_query["speedScale"] == 0.92
    assert synthesis_query["pitchScale"] == -0.02
    assert synthesis_query["intonationScale"] == 0.95
    assert synthesis_query["tempoDynamicsScale"] == 0.90
    assert synthesis_query["pauseLengthScale"] == 1.20


def test_prosody_can_be_overridden_from_environment(monkeypatch):
    monkeypatch.setenv("AIVIS_NARRATOR_SPEED_SCALE", "0.86")
    monkeypatch.setenv("AIVIS_NARRATOR_PAUSE_LENGTH_SCALE", "1.35")

    service = AivisSpeechService(session=FakeSession())

    assert service.role_prosody["narrator"]["speedScale"] == 0.86
    assert service.role_prosody["narrator"]["pauseLengthScale"] == 1.35


def test_gemini_tts_writes_pcm_as_wav(tmp_path: Path):
    class FakeInteractions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            pcm = b"\x01\x00" * 240
            return SimpleNamespace(
                output_audio=SimpleNamespace(
                    data=base64.b64encode(pcm).decode("ascii")
                )
            )

    interactions = FakeInteractions()
    client = SimpleNamespace(interactions=interactions)
    service = GeminiTTSService(client=client)
    destination = tmp_path / "gemini.wav"

    result = service.generate_audio(
        "やさしく読んでね。", destination, "narrator"
    )

    assert Path(result) == destination
    with wave.open(str(destination), "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getframerate() == 24000
        assert audio.getnframes() == 240
    call = interactions.calls[0]
    assert call["model"] == "gemini-3.1-flash-tts-preview"
    assert call["generation_config"]["speech_config"][0]["voice"] == "Sulafat"
    assert "BEGIN TRANSCRIPT" in call["input"]
