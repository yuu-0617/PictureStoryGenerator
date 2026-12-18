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


def test_talk_screen_for_little_kids():
    html = (Path(__file__).resolve().parents[1] / "static" / "demo.html").read_text(encoding="utf-8")
    # 子どもが見るおしゃべり画面: キャラクターの3つの様子と、待ち時間のあいづち
    assert 'id="talk-overlay"' in html
    for state in ('"talking"', '"thinking"', '"listening"'):
        assert f"setTane({state})" in html
    assert "/api/v1/chat/turn" in html
    voice_dir = Path(__file__).resolve().parents[1] / "static" / "voice"
    for key in ("ack-1", "ack-2", "ack-3", "ack-4", "look", "make", "again",
                "kakunin", "nagaku", "hajimari", "oshimai", "tsuzuki", "hyoshigi"):
        assert (voice_dir / f"{key}.wav").stat().st_size > 1000


def test_push_to_talk_confirm_and_kamishibai():
    html = (Path(__file__).resolve().parents[1] / "static" / "demo.html").read_text(encoding="utf-8")
    # 押しているあいだだけ聞く（自動で聞き始めない）
    assert 'id="hold-mic"' in html
    assert "onpointerdown" in html and "onpointerup" in html
    assert "getFloatTimeDomainData" not in html
    # 聞き取った言葉を確かめる
    assert 'id="confirm-yes"' in html and 'id="confirm-no"' in html
    # 紙芝居: 自動で進み、絵の要素へ寄り、横へ引き抜く
    assert 'id="kami-overlay"' in html
    assert "translateX(-112%)" in html
    assert "/api/v1/story/prepare-endings" in html
    assert "focus_labels" in html
