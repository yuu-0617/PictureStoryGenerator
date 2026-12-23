"""子どもが触る画面（static/app.html と static/app/*.js）の約束ごと。"""
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "static"


def _app() -> str:
    parts = [(STATIC / "app.html").read_text(encoding="utf-8")]
    parts += [p.read_text(encoding="utf-8") for p in sorted((STATIC / "app").glob("*"))]
    return "\n".join(parts)


def test_first_launch_flow_splash_setup_then_kid_home() -> None:
    page = _app()
    # スプラッシュ（作り手の名前）→ 保護者のはじめての準備 → 子どものホーム
    assert 'data-screen="splash"' in page and "Yuu-works" in page
    for step in ("welcome", "account", "consent", "child", "voice", "pin", "done"):
        assert f'data-step="{step}"' in page, step
    assert 'data-screen="home"' in page
    # 設定は暗証番号の奥。番号は端末にハッシュで置く
    assert 'data-screen="pin"' in page and 'data-screen="parent"' in page
    assert 'crypto.subtle.digest("SHA-256"' in page
    assert "/api/v1/auth/login" in page  # 番号を忘れたらパスワードで決め直す


def test_parent_can_switch_character_voice() -> None:
    page = _app()
    assert 'data-voice="${v.id}"' in page
    assert '{id: "Puck"' in page and '{id: "Achernar"' in page
    assert "/static/voice/${store.data.voice}/${key}.wav" in page
    assert "voice: store.data.voice" in page


def test_kid_screens_need_no_reading() -> None:
    page = _app()
    # 押しているあいだだけ聞く。自動では聞き始めない、勝手に再生しない
    assert "onpointerdown" in page and "onpointerup" in page
    assert " autoplay" not in page
    # 聞きまちがいは声でくり返して、「ちがうよ」で言い直せる
    assert 'id="talk-undo"' in page and 'filler("gomen")' in page
    # 紙芝居: 自動でめくり、絵の要素へ寄る
    assert "translateX(-112%)" in page
    assert "/api/v1/story/prepare-endings" in page and "focus_labels" in page


def test_story_shelf_and_bedtime() -> None:
    page = _app()
    assert 'data-screen="shelf"' in page
    assert "/static/tales/tales.json" in page
    assert "/api/v1/tales/react" in page and "/api/v1/tales/ending" in page
    assert 'data-screen="rest"' in page and 'id="rest-play"' in page
    assert "/api/v1/usage/screen" in page


def test_service_worker_does_not_cache_private_family_media() -> None:
    worker = (STATIC / "sw.js").read_text(encoding="utf-8")
    assert 'url.pathname.startsWith("/api/")' in worker
    assert 'url.pathname.startsWith("/static/audio/")' in worker
    assert "/static/app.html" in worker


def test_screen_uses_plain_words_for_parents() -> None:
    page = _app()
    for jargon in ("MULTIMODAL", "マルチモーダル", "フォールバック", "API未接続",
                   "文字起こし", "FOR GUARDIANS", "Picture Story Generator"):
        assert jargon not in page, jargon


def test_voice_files_for_both_voices() -> None:
    voice_dir = STATIC / "voice"
    assert (voice_dir / "hyoshigi.wav").stat().st_size > 1000
    for voice in ("Puck", "Achernar"):  # 保護者が選べる2つの声ぶん
        for key in ("ack-1", "ack-2", "ack-3", "ack-4", "look", "make", "again",
                    "kakunin", "nagaku", "hajimari", "oshimai", "tsuzuki", "gomen", "sample"):
            assert (voice_dir / voice / f"{key}.wav").stat().st_size > 1000, (voice, key)


def test_policy_says_what_the_app_really_does() -> None:
    policy = (STATIC / "privacy.html").read_text(encoding="utf-8")
    assert "AivisSpeech" not in policy  # 本番の声は Gemini
    assert "見返す画面と、1冊ずつ削除する画面は、まだありません" in policy
    terms = (STATIC / "terms.html").read_text(encoding="utf-8")
    config = (STATIC.parent / "render.yaml").read_text(encoding="utf-8")
    for text in (policy, terms, config):
        assert "beta-2026-12-22" in text  # 文面を変えたら、版もそろえる
    page = _app()
    assert 'id="consent-again"' in page  # 「すべて削除」のあと、同意しなおせる


def test_story_can_be_paused() -> None:
    page = _app()
    assert 'id="kami-pause"' in page and 'id="kami-resume"' in page
    assert "setPaused(!isPaused())" in page
