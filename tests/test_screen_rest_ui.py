from pathlib import Path


def test_screen_rest_controls_are_present_and_user_initiated() -> None:
    page = (
        Path(__file__).resolve().parents[1] / "static" / "demo.html"
    ).read_text(encoding="utf-8")

    assert 'value="bedtime"' in page
    assert 'id="screen-time"' in page
    assert 'id="rest-overlay"' in page
    assert 'id="rest-play"' in page
    assert 'id="rest-finish"' in page
    assert "勝手に次が始まらない" in page
    assert "<audio" in page
    assert " autoplay" not in page
    assert 'id="account-gate"' in page
    assert 'id="setting-books"' in page
    assert 'id="setting-bedtime"' in page
    assert 'id="book-image"' in page
    assert "camera-move" in page
    assert "chooseStoryBranch" in page
    assert "/api/v1/story/continue" in page
    assert 'rel="manifest"' in page


def test_service_worker_does_not_cache_private_family_media() -> None:
    worker = (
        Path(__file__).resolve().parents[1] / "static" / "sw.js"
    ).read_text(encoding="utf-8")

    assert 'url.pathname.startsWith("/api/")' in worker
    assert 'url.pathname.startsWith("/static/audio/")' in worker


def test_screen_uses_plain_words_for_parents() -> None:
    page = (
        Path(__file__).resolve().parents[1] / "static" / "demo.html"
    ).read_text(encoding="utf-8")

    for jargon in (
        "MULTIMODAL",
        "マルチモーダル",
        "フォールバック",
        "API未接続",
        "文字起こし",
        "FOR GUARDIANS",
        "Picture Story Generator",
    ):
        assert jargon not in page, jargon
