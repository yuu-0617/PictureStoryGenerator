from pathlib import Path

import pytest

from app.services.product_data_service import (
    BookNotFoundError,
    ConsentNotFoundError,
    ProductDataService,
)

GUARDIAN_ID = "guardian-test"


@pytest.fixture
def data_service(tmp_path: Path) -> ProductDataService:
    return ProductDataService(
        database_path=tmp_path / "app.db",
        media_root=tmp_path / "media",
        audio_root=tmp_path / "audio",
    )


def create_consent(service: ProductDataService) -> str:
    result = service.create_consent(
        guardian_id=GUARDIAN_ID,
        guardian_confirmed=True,
        policy_version="test-v1",
        purposes=["絵本生成", "作品保存"],
    )
    return result["consent_id"]


def save_analysis(service: ProductDataService, consent_id: str) -> str:
    return service.save_analysis(
        guardian_id=GUARDIAN_ID,
        consent_id=consent_id,
        image_bytes=b"test-image",
        media_type="image/png",
        result={
            "image_description": "青い空の絵",
            "objects": ["空", "雲"],
            "mood": "明るい",
            "question": "雲はどこへ行くの？",
            "audio_url": "/static/audio/question.wav",
            "ai_mode": "gemini",
        },
    )


def save_story(
    service: ProductDataService, consent_id: str, analysis_id: str
) -> str:
    return service.save_story(
        guardian_id=GUARDIAN_ID,
        consent_id=consent_id,
        analysis_id=analysis_id,
        child_display_name="きみ",
        experience_mode="day",
        child_reply="星へ行く",
        story={
            "title": "雲の旅",
            "narration": "雲は星へ出発しました。",
            "character_line": "いっしょに行こう。",
            "next_question": "次は何を描く？",
            "choices": ["星へ行く", "月へ行く"],
        },
        audio_url_narrator="/static/audio/narrator.wav",
        audio_url_character="/static/audio/character.wav",
        audio_url_full="/static/audio/full.wav",
        ai_provider="Google Gemini",
        ai_model="test-model",
        tts_config={"engine": "AivisSpeech"},
    )


def test_consent_requires_guardian_confirmation(
    data_service: ProductDataService,
) -> None:
    with pytest.raises(ValueError, match="保護者"):
        data_service.create_consent(
            guardian_id=GUARDIAN_ID,
            guardian_confirmed=False,
            policy_version="test-v1",
            purposes=["絵本生成"],
        )


def test_book_can_be_saved_listed_and_deleted(
    data_service: ProductDataService,
) -> None:
    consent_id = create_consent(data_service)
    analysis_id = save_analysis(data_service, consent_id)
    image_path = next(data_service.media_root.rglob("*.png"))
    data_service.audio_root.mkdir(parents=True)
    narrator_path = data_service.audio_root / "narrator.wav"
    character_path = data_service.audio_root / "character.wav"
    full_path = data_service.audio_root / "full.wav"
    ending_narrator_path = data_service.audio_root / "ending-narrator.wav"
    ending_character_path = data_service.audio_root / "ending-character.wav"
    ending_full_path = data_service.audio_root / "ending-full.wav"
    question_path = data_service.audio_root / "question.wav"
    narrator_path.write_bytes(b"audio")
    character_path.write_bytes(b"audio")
    full_path.write_bytes(b"audio")
    ending_narrator_path.write_bytes(b"audio")
    ending_character_path.write_bytes(b"audio")
    ending_full_path.write_bytes(b"audio")
    question_path.write_bytes(b"audio")
    book_id = save_story(data_service, consent_id, analysis_id)
    data_service.save_ending(
        guardian_id=GUARDIAN_ID,
        consent_id=consent_id,
        book_id=book_id,
        selected_choice="星へ行く",
        ending={
            "narration": "星へ着きました。",
            "character_line": "やったね。",
            "next_question": "星を描こう。",
        },
        audio_url_narrator="/static/audio/ending-narrator.wav",
    )
    assert data_service.save_ending_voices(
        consent_id=consent_id,
        book_id=book_id,
        audio_url_character="/static/audio/ending-character.wav",
        audio_url_full="/static/audio/ending-full.wav",
    )

    books = data_service.list_books(consent_id, GUARDIAN_ID)
    assert [book["id"] for book in books] == [book_id]
    assert books[0]["title"] == "雲の旅"
    assert books[0]["branch_choice"] == "星へ行く"
    assert image_path.exists()

    data_service.delete_book(consent_id, book_id, GUARDIAN_ID)

    assert data_service.list_books(consent_id, GUARDIAN_ID) == []
    assert not image_path.exists()
    assert not narrator_path.exists()
    assert not character_path.exists()
    assert not full_path.exists()
    assert not ending_narrator_path.exists()
    assert not ending_character_path.exists()
    assert not ending_full_path.exists()
    assert not question_path.exists()
    with data_service._connect() as connection:
        deleted_book = connection.execute(
            "SELECT child_reply, story_text, deleted_at FROM storybooks WHERE id = ?",
            (book_id,),
        ).fetchone()
        deleted_analysis = connection.execute(
            "SELECT image_description, question FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
    assert deleted_book["child_reply"] == ""
    assert deleted_book["story_text"] == ""
    assert deleted_book["deleted_at"]
    assert deleted_analysis["image_description"] == ""
    assert deleted_analysis["question"] == ""
    with pytest.raises(BookNotFoundError):
        data_service.delete_book(consent_id, book_id, GUARDIAN_ID)


def test_withdrawing_consent_hides_books_and_deletes_images(
    data_service: ProductDataService,
) -> None:
    consent_id = create_consent(data_service)
    analysis_id = save_analysis(data_service, consent_id)
    image_path = next(data_service.media_root.rglob("*.png"))
    save_story(data_service, consent_id, analysis_id)

    data_service.withdraw_consent(consent_id, GUARDIAN_ID)

    assert not image_path.exists()
    with pytest.raises(ConsentNotFoundError):
        data_service.require_active_consent(consent_id, GUARDIAN_ID)
    with pytest.raises(ConsentNotFoundError):
        data_service.list_books(consent_id, GUARDIAN_ID)


def test_unfinished_analysis_can_be_deleted(
    data_service: ProductDataService,
) -> None:
    consent_id = create_consent(data_service)
    analysis_id = save_analysis(data_service, consent_id)
    image_path = next(data_service.media_root.rglob("*.png"))

    data_service.delete_analysis(consent_id, analysis_id, GUARDIAN_ID)

    assert not image_path.exists()
    with data_service._connect() as connection:
        row = connection.execute(
            "SELECT image_description, question FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
    assert row["image_description"] == ""
    assert row["question"] == ""


def test_consent_is_scoped_to_its_guardian(
    data_service: ProductDataService,
) -> None:
    consent_id = create_consent(data_service)

    with pytest.raises(ConsentNotFoundError):
        data_service.require_active_consent(consent_id, "other-guardian")
