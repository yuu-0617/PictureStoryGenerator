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
                "scenes": [
                    {"text": "赤い車は山へ向かいました。", "focus": "くるま"},
                    {"text": "山に着きました。", "focus": "うちゅう"},
                ],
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


def test_child_profile_reaches_story_prompt():
    client = FakeClient()
    service = MultimodalAIService(client=client)
    client.models.outputs.pop(0)  # 絵の解析は使わない

    service.generate_story(
        "青い電車の絵",
        "海へ行く",
        "はる",
        "day",
        child_age=3,
        child_likes="でんしゃ、きょうりゅう",
        child_avoid="おばけ",
        today_note="あしたは\nえんそく",
    )

    prompt = client.models.calls[0]["contents"]
    assert "3さい" in prompt
    assert "でんしゃ、きょうりゅう" in prompt
    assert "出さないもの: おばけ" in prompt
    # 改行は1行にまとめ、指示文を崩させない
    assert "あしたは えんそく" in prompt


def test_empty_profile_adds_only_name_and_default_age():
    from app.services.multimodal_service import child_profile_block

    block = child_profile_block(child_name="", child_likes="  ", child_avoid="")

    assert block.splitlines()[0].startswith("呼び名: きみ（このとおりに呼ぶ")
    assert "好きなもの" not in block
    assert "出さないもの" not in block
    assert "3〜8歳" in block


def test_profile_text_is_trimmed():
    from app.services.multimodal_service import child_profile_block

    block = child_profile_block(child_name="ゆい", child_likes="あ" * 200)

    likes_line = next(l for l in block.splitlines() if l.startswith("好きなもの"))
    assert "あ" * 60 in likes_line
    assert "あ" * 61 not in likes_line


def test_character_line_outer_quotes_are_removed():
    from app.services.multimodal_service import _strip_outer_quotes

    assert _strip_outer_quotes("「いっしょに あそぼう！」") == "いっしょに あそぼう！"
    assert _strip_outer_quotes("『やあ』") == "やあ"
    assert _strip_outer_quotes("ねえ「ほし」だよ") == "ねえ「ほし」だよ"


class _OneShot:
    def __init__(self, payload):
        import json as _json
        self.calls = []
        self._text = _json.dumps(payload, ensure_ascii=False)
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self._text)


def test_chat_turn_uses_fast_model_and_keeps_asking():
    client = _OneShot({"reaction": "「いいね！」", "next_question": "あか と あお、どっち？", "done": False})
    service = MultimodalAIService(client=client)

    turn = service.chat_turn(
        image_description="ねこと ふうせん",
        history=[{"ai": "なにしてるの？", "child": "おさんぽ"}],
        child_name="はる", child_age=3, child_avoid="おばけ",
    )

    call = client.calls[0]
    assert call["model"] == service.chat_model
    assert "おさんぽ" in call["contents"]
    assert "出さないもの: おばけ" in call["contents"]
    assert "個人のこと" in call["config"].system_instruction
    assert turn["reaction"] == "いいね！"
    assert turn["done"] is False


def test_chat_turn_always_ends_on_last_turn():
    client = _OneShot({"reaction": "すてき！", "next_question": "まだ聞く？", "done": False})
    service = MultimodalAIService(client=client)

    turn = service.chat_turn(
        image_description="ねこ",
        history=[{"ai": "q", "child": "a"}] * 3,
        max_turns=3,
    )

    assert turn["done"] is True
    assert turn["next_question"] == ""
    assert "最後" in client.calls[0]["contents"]


def test_silent_child_is_marked_for_gentle_help():
    client = _OneShot({"reaction": "うんうん", "next_question": "ねこかな？", "done": False})
    service = MultimodalAIService(client=client)

    service.chat_turn(image_description="ねこ", history=[{"ai": "これなあに？", "child": ""}])

    assert "（だまっている）" in client.calls[0]["contents"]


def test_story_prompt_includes_conversation():
    client = _OneShot({"title": "t", "scenes": [{"text": "n", "focus": "ぜんたい"}], "character_line": "c",
                       "next_question": "q", "choices": ["a", "b"]})
    service = MultimodalAIService(client=client)

    service.generate_story("ねこ", "あお", "はる", "day",
                           conversation=[{"ai": "どこいく？", "child": "うみ"}])

    assert "子ども: うみ" in client.calls[0]["contents"]


def test_regions_are_cleaned():
    from app.services.multimodal_service import clean_regions

    regions = clean_regions([
        {"label": "ねこ", "box_2d": [100, 200, 600, 700]},
        {"label": "はみだし", "box_2d": [-50, 900, 1200, 1300]},
        {"label": "ちいさすぎ", "box_2d": [10, 10, 20, 20]},
        {"label": "こわれた", "box_2d": "x"},
    ])

    assert regions == [
        {"label": "ねこ", "box_2d": [100, 200, 600, 700]},
        {"label": "はみだし", "box_2d": [0, 900, 1000, 1000]},
    ]


def test_story_scenes_point_only_to_known_parts_of_the_picture():
    client = _OneShot({
        "title": "ねこの さんぽ",
        "scenes": [
            {"text": "ねこさんが でかけます。", "focus": "ねこ"},
            {"text": "そらは あおい。", "focus": "うちゅうじん"},
        ],
        "character_line": "「いこう！」", "next_question": "q", "choices": ["a", "b"],
    })
    service = MultimodalAIService(client=client)

    story = service.generate_story("ねこ", "さんぽ", focus_labels=["ねこ", "ふうせん"])

    assert [s["focus"] for s in story["scenes"]] == ["ねこ", "ぜんたい"]
    assert story["narration"] == "ねこさんが でかけます。そらは あおい。"
    assert story["character_line"] == "いこう！"
    assert "ねこ、ふうせん、ぜんたい" in client.calls[0]["contents"]


def test_speech_text_is_separate_from_hiragana_text():
    client = _OneShot({
        "title_speech": "猫の散歩", "title": "ねこの さんぽ",
        "scenes": [{"speech": "すてきな絵！", "text": "すてきな え！", "focus": "ぜんたい"}],
        "character_line_speech": "「行こう！」", "character_line": "いこう！",
        "next_question": "q", "choices": ["あ", "い"],
    })
    service = MultimodalAIService(client=client)

    story = service.generate_story("ねこ", "さんぽ")

    assert story["scenes"][0] == {"text": "すてきな え！", "speech": "すてきな絵！", "focus": "ぜんたい"}
    assert story["title_speech"] == "猫の散歩"
    assert story["character_line_speech"] == "行こう！"
    line = story["choices_speech"]  # なければ作る。ボタンの色で言う
    assert 0 <= line.find("オレンジ") < line.find(story["choices"][0]) < line.find("水色") < line.find(story["choices"][1])
    assert "_speech" in client.calls[0]["contents"]


def test_chat_reaction_repeats_the_child_and_has_speech():
    client = _OneShot({"reaction": "あかなんだね！", "next_question": "どこへ いく？", "done": False})
    service = MultimodalAIService(client=client)

    turn = service.chat_turn(image_description="ねこ", history=[{"ai": "なにいろ？", "child": "あか"}])

    assert "子どもが言った言葉をそのまま" in client.calls[0]["contents"]
    # 2回目の頼みで、声用の漢字まじり文に直す
    assert client.calls[1]["model"] == service.speech_model
    assert client.calls[1]["contents"] == "あかなんだね！ どこへ いく？"
    assert turn["speech"]  # 直せなかったときも、何か読める文がある


def test_last_words_follow_what_comes_next():
    """「このあとごはん」のとき、紙の遊びに誘って切り替えのじゃまをしない。"""
    from app.services.multimodal_service import NEXT_STYLE, next_style

    assert next_style("") == NEXT_STYLE
    assert next_style("  ") == NEXT_STYLE
    text = next_style("このあと\nごはん。カレー")
    assert "このあと ごはん。カレー" in text
    assert text.index("絵を描く遊びには誘わず") < text.index(NEXT_STYLE)


def test_story_length_follows_age_and_bedtime() -> None:
    from app.services import multimodal_service as ms

    assert "ちょうど4枚" in ms._length_guide(3)
    assert "ちょうど4枚" in ms._length_guide(5)  # 声の「1分に10回」に収める
    assert "ちょうど4枚" in ms._length_guide(None)
    # 寝る前は2択の続きがないので、長めにして、その場で終わらせる
    night = ms._length_guide(5, bedtime=True)
    assert "ちょうど5枚" in night and "きちんと終わらせて" in night
    assert "思いがけない" not in night and "思いがけない" in ms._length_guide(5)
    assert "どちらへも進める" in ms._length_guide(5)
    # 質問や受け答えにも使う年齢の案内には、お話の長さを混ぜない
    assert all("物語は" not in ms._age_guide(age) for age in (None, 3, 5, 7))


def test_scene_text_is_one_line_and_safety_is_on() -> None:
    from app.services import multimodal_service as ms

    assert ms.clean_scenes([{"text": "いぬが\nあるく", "focus": ""}], [])[0]["text"] == "いぬが あるく"
    assert len(ms.SAFETY_SETTINGS) == 4
