"""Gemini-backed image understanding, audio transcription, and story generation."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class PictureRegion(BaseModel):
    label: str = Field(description="要素の短い名前（ひらがな）")
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax]、0〜1000で正規化")


class PictureAnalysis(BaseModel):
    image_description: str = Field(description="絵の客観的な説明")
    objects: list[str] = Field(description="絵に見える主な要素、最大5個")
    mood: str = Field(description="絵から感じる雰囲気")
    question_speech: str = Field(default="", description="声で読む文。同じ内容をふつうの漢字かなまじりで")
    question: str = Field(description="子どもの想像を促す、やさしい質問（表示用）")
    regions: list[PictureRegion] = Field(
        default_factory=list, description="主な要素の位置、最大5個"
    )


class StoryScene(BaseModel):
    speech: str = Field(default="", description="声で読む文。同じ内容をふつうの漢字かなまじりで")
    text: str = Field(description="この場面の文（3〜4文、表示用）")
    focus: str = Field(description="この場面で大きく見せる絵の要素の名前。全体なら「ぜんたい」")


class GeneratedStory(BaseModel):
    title_speech: str = Field(default="", description="声で読む文。同じ内容をふつうの漢字かなまじりで")
    title: str = Field(description="ひらがな中心の短い題名")
    scenes: list[StoryScene] = Field(description="紙芝居の場面。4〜5枚")
    character_line_speech: str = Field(default="", description="声で読む文。同じ内容をふつうの漢字かなまじりで")
    character_line: str = Field(description="絵のキャラクターの短い本音のセリフ")
    next_question: str = Field(description="画面を置いたあと、キャラクターが子どもを具体的な遊びに誘うひとこと")
    choices: list[str] = Field(
        min_length=2,
        max_length=2,
        description="物語の結末を変える、短く安全な2つの選択肢（ひらがなとカタカナだけ。漢字は使わない）",
    )
    choices_speech: str = Field(
        default="",
        description=(
            "2つの選択肢を声で読む文（漢字かなまじり）。必ずこの形にする："
            "「次は、どうする？ オレンジは、（choices の1つ目）。水色は、（choices の2つ目）。」"
        ),
    )


class ChatTurn(BaseModel):
    reaction: str = Field(description="子どもの答えをくり返し、小さな感想を足すひとこと")
    next_question: str = Field(description="次の短い質問。終わるときは空文字")
    done: bool = Field(description="会話を終えてお話を作るときは true")


class TaleReaction(BaseModel):
    reaction: str = Field(description="子どもの予想を受け止める短いひとこと（表示用・ひらがな）")


class TaleEndingScene(BaseModel):
    speech: str = Field(default="", description="声で読む文（漢字かなまじり）")
    text: str = Field(description="場面の文（表示用・ひらがな、1〜2文）")


class TaleEnding(BaseModel):
    scenes: list[TaleEndingScene] = Field(description="子どもが考えた続きの場面。2〜3枚")
    next_prompt: str = Field(description="画面を置いたあと、キャラクターが子どもを具体的な遊びに誘うひとこと（ひらがな）")


class GeneratedEnding(BaseModel):
    narration_speech: str = Field(default="", description="声で読む文。同じ内容をふつうの漢字かなまじりで")
    narration: str = Field(description="選択を反映した結末（2〜4文）")
    character_line_speech: str = Field(default="", description="声で読む文。同じ内容をふつうの漢字かなまじりで")
    character_line: str = Field(description="キャラクターの最後の短いセリフ")
    next_question: str = Field(description="画面を置いたあと、キャラクターが子どもを具体的な遊びに誘うひとこと")


# 子ども向けなので、AI 側の不適切な内容の検査を効かせる（新しい型番では、頼まないと効かない）
SAFETY_SETTINGS = [
    types.SafetySetting(category=category, threshold="BLOCK_MEDIUM_AND_ABOVE")
    for category in (
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
    )
]


class MultimodalAIError(RuntimeError):
    """Raised when Gemini cannot complete a request."""


def _clean_note(value: str | None, limit: int = 60) -> str:
    """保護者の入力を1行・短く整える（改行で指示文を崩されないように）。"""
    if not value:
        return ""
    text = " ".join(str(value).split())
    return text.replace("「", "").replace("」", "")[:limit]


def _strip_outer_quotes(text: str) -> str:
    """セリフの外側のかぎかっこを外す（画面側で付けるので二重になる）。"""
    cleaned = text.strip()
    while len(cleaned) >= 2 and cleaned[0] in "「『\"" and cleaned[-1] in "」』\"":
        cleaned = cleaned[1:-1].strip()
    return cleaned


WHOLE_PICTURE = "ぜんたい"
_KANJI = re.compile(r"[\u4e00-\u9fff]")

# 読み上げは、ひらがなだけの文だと切れ目を読み違える（「すてきな え！」が
# 「すてきな／え よーく…」になった、2026-12-19）。声用の文を別に書かせる。
SPEECH_RULE = (
    "名前が _speech で終わる項目には、すぐ後の表示用の文と同じ内容を、"
    "声で読み上げるための文として、ふつうの漢字かなまじりで書いてください"
    "（例: 表示「あかい ふうせん、どこまで いくの？」→ 声「赤い風船、どこまで行くの？」）。"
    "空白は入れず、読み間違えやすい言葉は漢字にします。言葉を足したり変えたりしないでください。"
)


# AIっぽさを消すきまり（2026-12-19 開発者「AIらしすぎる」）。
# 決まり文句のほめ言葉・教訓・まとめ・抽象語が、AIの文に見える一番の理由だった。
TALK_STYLE = """
話し方のきまり（AIっぽく聞こえないように）:
- 決まり文句のほめ言葉を使わない：「すてき」「すごい」「いいね」「さすが」「すばらしい」「わくわく」「たのしみ」「よそう」「アイデア」「ナイス」。
- 子どもの言葉をくり返したら、そこに自分の小さな感想・ひとりごと・とぼけた想像を1つだけ足す
  （例:「くじら かあ。おふろに はいれるかな」「あおい くつ！ はやく はしれそう」。例の言葉はそのまま使わない）。
- 友だちのように、ふだんの話しことばで。説明やまとめはしない。「！」は1回まで。毎回ちがう言い方にする。
""".strip()

STORY_STYLE = """
文章のきまり（AIっぽく読めないように）:
- 使わない言葉：「ふしぎな」「きらきら」「まほう」「だいぼうけん」「ゆうき」「なかよく」「えがお」「しあわせ」「すてきな」「わくわく」「こころ」「きずな」「たいせつ」「やさしさ」。
- 教訓やまとめを書かない（「〜って たいせつだね」「みんな なかよく くらしました」「〜を まなびました」など）。
- 目に見えること・音・手ざわりを具体的に書く。オノマトペ（ぽてぽて、ざぶん、もぐもぐ）や、同じ形のくり返しで、読み聞かせのリズムを作る。
- 子どもがまねをすると危ないことを書かない（ひとりで海・川・池に入る、道路に出る、高い所から飛ぶ、穴やすきまに頭や体を入れる、火や刃物、知らない人についていく、落ちている物を食べる）。
- 1文は短く。最後は、ちょっとおかしい・ほっとする、具体的な場面で終える。
""".strip()

NEXT_STYLE = (
    "画面を置いたあとのひとことは、キャラクターが子どもに話しかける形で、"
    "お話に出てきた具体的なものを1つ使って、遊びを1つだけ誘う（ひらがな中心・30文字以内）。"
    "基本は紙に絵を描く遊びにし、「がようしに」「かみに」のように、紙に描くことが分かる言葉を必ず入れる"
    "（例:「がようしに、おにの おめんを かいてみよう！」「かみに おおきく、にじを かいてみない？」）。"
    "鳴き声や動きが中心のお話なら、まねっこでもよい（例:「ねえ、ねこの なきまね して みせて」）。"
    "「親子で〜してみよう！」「〜しましょう」のような、先生や説明書の言い方にしない。"
)
NEXT_STYLE_BEDTIME = (
    "ふとんの中で、目を閉じたままできる静かなひとこと。キャラクターが子どもにそっと話しかける形で1つだけ"
    "（ひらがな中心・30文字以内。例:「きょう たのしかったこと、おうちの ひとに そっと おしえてね」）。"
    "絵を描く・体を動かす・声を出す遊びには誘わない。"
)
# 子どもが「かいじゅうじゃないよ、いぬだよ」と言い直したとき、お話に取りちがえを残さない
CORRECTION_RULE = (
    "絵の観察結果は AI の見立てで、まちがっていることがあります。子どもが「〇〇じゃないよ、△△だよ」"
    "「ちがう、△△」のように言い直していたら、はじめから △△ の絵だったものとして書き、"
    "まちがえた名前（〇〇）も、「〇〇じゃない」「〇〇かと おもった」「〇〇みたいな」「〇〇に みえた」のような取りちがえの話も、"
    "題名・場面・セリフ・選択肢・next_question のどこにも書かないでください。"
    "△△ に合わない体のつくりや動き（しんかんせんが 泳ぐ、など）も、子どもが言っていなければ書きません。"
    "（focus だけは、渡した名前の一覧からそのまま選びます。）"
)


def next_style(today_note: str = "") -> str:
    """昼の最後のひとこと。このあとの予定を保護者が書いていたら、紙の遊びよりそちらへつなぐ。"""
    note = _clean_note(today_note)
    if not note:
        return NEXT_STYLE
    return (
        f"保護者からの今日のひとことは「{note}」。これが、ごはん・おてつだい・おふろ・かたづけ・おでかけのように、"
        "お話のすぐあとにすることなら、絵を描く遊びには誘わず、それが楽しみになって画面を置きたくなるひとことにする"
        "（キャラクターが子どもに話しかける形、ひらがな中心・30文字以内。"
        "例:「くんくん、カレーの においかな？ みに いってみよう」「おはし、ならべるの てつだって くれる？」）。"
        "命令・約束・お説教にせず、火や包丁など危ないことには誘わない。"
        "あしたの予定や、すぐあとにしないことなら、次のとおりにする：" + NEXT_STYLE
    )


def fill_speech(result: dict[str, Any], *pairs: tuple[str, str]) -> dict[str, Any]:
    """声用の文がないときは、表示用の文を使う。"""
    for speech_key, text_key in pairs:
        if not str(result.get(speech_key) or "").strip():
            result[speech_key] = result.get(text_key, "")
    return result


def clean_regions(regions: Any) -> list[dict[str, Any]]:
    """AIが返した要素の位置を、画面で使える形にそろえる（おかしなものは捨てる）。"""
    cleaned: list[dict[str, Any]] = []
    for region in regions or []:
        try:
            label = _clean_note(region.get("label"), 20)
            ymin, xmin, ymax, xmax = (max(0, min(1000, int(v))) for v in region.get("box_2d"))
        except (AttributeError, TypeError, ValueError):
            continue
        if not label or ymax - ymin < 30 or xmax - xmin < 30:
            continue
        cleaned.append({"label": label, "box_2d": [ymin, xmin, ymax, xmax]})
    return cleaned[:5]


def clean_scenes(scenes: Any, focus_labels: list[str]) -> list[dict[str, str]]:
    """場面の文を整え、絵にない要素を指したら「ぜんたい」にする。"""
    allowed = set(focus_labels)
    result = []
    for scene in scenes or []:
        text = " ".join(str(scene.get("text", "")).split())
        if not text:
            continue
        focus = _clean_note(scene.get("focus"), 20)
        speech = str(scene.get("speech") or "").strip() or text
        result.append({
            "text": text,
            "speech": speech,
            "focus": focus if focus in allowed else WHOLE_PICTURE,
        })
    return result[:6]


def _age_guide(age: int | None) -> str:
    if age is None:
        return "3〜8歳の子どもにわかる言葉で、ひらがな中心に書いてください。"
    if age <= 3:
        return (
            f"{age}さいの子です。1文を短くし、ひらがなだけで、"
            "同じ言葉や音のくり返しを入れてください。"
        )
    if age <= 5:
        return f"{age}さいの子です。ひらがな中心のやさしい言葉で書いてください。"
    return (
        f"{age}さいの子です。ひらがな中心で、"
        "ちいさな「なぜだろう？」を1つ入れてもかまいません。"
    )


def _length_guide(age: int | None, bedtime: bool = False) -> str:
    """お話の長さ（D-22）。声の「1分に10回」に当たらないよう、枚数でなく1枚の文を長くする。

    寝る前は、題名と2択の声を作らないぶん、1枚多くできる。
    """
    if age is not None and age <= 3:
        scenes, sentences, chars = 4, "3文", "50〜70文字" if bedtime else "40〜60文字"
    elif age is None or age <= 5:
        scenes, sentences, chars = 5 if bedtime else 4, "3〜4文", "70〜90文字"
    else:
        scenes, sentences, chars = 5 if bedtime else 4, "4文", "75〜95文字"
    ending = (
        "寝る前は2択の続きがないので、最後の場面でお話をきちんと終わらせてください。"
        "出来事は小さく、だんだん静かになるようにし、困りごと・なくし物・びっくりする展開を足さないでください"
        "（子どもが話した困りごとは、早めにやさしく解決します）。"
        if bedtime
        else "最後の場面は、2つの選択肢のどちらへも進める、続きが気になる所で止めてください。"
    )
    flow = (
        "はじまり → 小さな発見をする → ゆっくり近づく・ふれてみる → ほっとする → 静かに休む"
        if bedtime
        else "はじまり → なにかを見つける・こまる → やってみる → 思いがけないことが起きる → ひと区切り"
    )
    return (
        f"場面（scenes）はちょうど{scenes}枚、1枚は{sentences}・{chars}（空白は数えない）にしてください。"
        "同じことの言いかえで長くせず、場面ごとに新しい出来事を1つ入れます。"
        f"流れは「{flow}」。"
        + ending
    )


def _ending_length(age: int | None) -> str:
    """長いほど声ができるのも遅くなり、選んだあとの待ちが延びるので、控えめにする。"""
    return "2〜3文・30〜50文字" if age is not None and age <= 3 else "3〜4文・50〜75文字"


def choices_line(choices: list[str]) -> str:
    return f"次は、どうする？ オレンジは、{choices[0]}。水色は、{choices[1]}。"


def _avoid_rule(child_avoid: str) -> str:
    avoid = _clean_note(child_avoid)
    return f"次のものは、言葉としても出さないでください: {avoid}" if avoid else ""


def child_profile_block(
    *,
    child_name: str,
    child_age: int | None = None,
    child_likes: str = "",
    child_avoid: str = "",
    today_note: str = "",
) -> str:
    """「この子のこと」を、AIへの指示に変える。空の項目は書かない。"""
    name = _clean_note(child_name, 20) or "きみ"
    lines = [
        f"呼び名: {name}（このとおりに呼ぶ。「くん」「ちゃん」などを自分で付けたり、変えたり、省いたりしない）",
        _age_guide(child_age),
    ]
    likes = _clean_note(child_likes)
    if likes:
        lines.append(
            f"好きなもの: {likes}（1つだけ、自然に登場させてください。全部入れなくてよい）"
        )
    avoid = _clean_note(child_avoid)
    if avoid:
        lines.append(
            f"出さないもの: {avoid}（題名・物語・セリフ・選択肢のどこにも、"
            "言葉としても出さないでください）"
        )
    note = _clean_note(today_note)
    if note:
        lines.append(
            f"保護者からの今日のひとこと: {note}"
            "（物語の最後かnext_questionで、そっと触れてください。"
            "お説教や約束をさせる言い方はしないでください）"
        )
    return "\n".join(lines)


class MultimodalAIService:
    """Combine a drawing, a child's voice or text, and story generation."""

    def __init__(self, client: Any | None = None) -> None:
        self.model = os.getenv("GEMINI_MULTIMODAL_MODEL", "gemini-3.6-flash")
        self.transcription_model = os.getenv(
            "GEMINI_TRANSCRIBE_MODEL", self.model
        )
        # 会話の受け答えは速さが命（3.6は短い返事でも約10秒考える。lite は約1秒）
        self.chat_model = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
        # 3.6 の「考える時間」。minimal でお話が 6.6秒→2.5秒、出来はほぼ同じ（2026-12-17 計測）
        self.thinking_level = os.getenv("GEMINI_THINKING_LEVEL", "minimal")
        # ひらがな → 漢字かなまじり（声用）に直す係
        self.speech_model = os.getenv("GEMINI_SPEECH_MODEL", "gemini-3.1-flash-lite")
        self.api_key_configured = bool(os.getenv("GEMINI_API_KEY"))
        self.client = client
        if self.client is None and self.api_key_configured:
            self.client = genai.Client(
                api_key=os.environ["GEMINI_API_KEY"],
                # 上限（429）のとき SDK が Retry-After を守って何時間も待たないよう、やり直しは2回まで
                http_options=types.HttpOptions(
                    timeout=60_000,
                    retry_options=types.HttpRetryOptions(attempts=2, max_delay=5),
                ),
            )

    @property
    def is_live(self) -> bool:
        return self.client is not None

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.is_live else "setup_required",
            "provider": "Google Gemini",
            "mode": "gemini" if self.is_live else "demo_fallback",
            "model": self.model,
            "transcription_model": self.transcription_model,
            "message": (
                "Gemini APIに接続する準備ができています"
                if self.is_live
                else "GEMINI_API_KEYを.envに設定すると実際の画像理解が有効になります"
            ),
        }

    @staticmethod
    def _parse_model(text: str, schema: type[BaseModel]) -> dict[str, Any]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.removeprefix("```json").removeprefix("```")
            cleaned = cleaned.removesuffix("```").strip()
        try:
            return schema.model_validate_json(cleaned).model_dump()
        except Exception as exc:
            raise MultimodalAIError(
                f"Geminiの応答を解釈できませんでした: {cleaned[:160]}"
            ) from exc

    def to_speech(self, text: str) -> str:
        """ひらがなの分かち書きを、声で読むための漢字かなまじり文に直す（約0.5秒）。

        会話の受け答えに使う速いAIは、声用の文を頼んでもひらがなを写してしまう。
        直すだけの短い頼みにすると正確（2026-12-19 に確認）。失敗したら元の文を使う。
        """
        text = (text or "").strip()
        if not text or not self.is_live or _KANJI.search(text):
            return text
        try:
            response = self.client.models.generate_content(
                model=self.speech_model,
                contents=text,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "与えられた、ひらがなで分かち書きした日本語を、意味も言葉も変えずに、"
                        "ふつうの漢字かなまじり文に直してください。空白は取ります。"
                        "直した文だけを返してください。"
                    ),
                ),
            )
            converted = (response.text or "").strip()
            return converted if 0 < len(converted) <= len(text) * 2 else text
        except Exception:  # noqa: BLE001 - 声用の文がなくても、表示用の文で読める
            return text

    def _thinking(self, model: str) -> dict[str, Any]:
        if not self.thinking_level or "lite" in model:
            return {}
        return {"thinking_config": types.ThinkingConfig(thinking_level=self.thinking_level)}

    def _generate_json(
        self,
        contents: list[Any] | str,
        system_instruction: str,
        schema: type[BaseModel],
        model: str | None = None,
    ) -> dict[str, Any]:
        use_model = model or self.model
        try:
            response = self.client.models.generate_content(
                model=use_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=schema,
                    safety_settings=SAFETY_SETTINGS,
                    **self._thinking(use_model),
                ),
            )
            return self._parse_model(response.text, schema)
        except MultimodalAIError:
            raise
        except Exception as exc:
            raise MultimodalAIError(f"Gemini APIの呼び出しに失敗しました: {exc}") from exc

    def analyze_picture(
        self,
        image_bytes: bytes,
        media_type: str,
        child_name: str = "きみ",
        *,
        child_age: int | None = None,
        child_avoid: str = "",
    ) -> dict[str, Any]:
        if not self.is_live:
            return {
                "image_description": "赤い乗りものが、明るい世界を進んでいる絵",
                "objects": ["赤い乗りもの", "空", "道"],
                "mood": "わくわく",
                "question": f"{child_name}、この赤い乗りものはどこへ行くのかな？",
                "regions": [{"label": "のりもの", "box_2d": [350, 200, 750, 700]}],
                "question_speech": f"{child_name}、この赤い乗り物はどこへ行くのかな？",
                "ai_mode": "demo_fallback",
            }

        prompt = f"""
この子どもの絵を観察してください。
色、形、配置など実際に見えるものを2文以内で説明し、主な要素を最大5個、
雰囲気を短くまとめてください。最後に、{child_name}の意図を否定せず、
絵の続きを自由に想像してもらう質問を1つ作ってください。
{_age_guide(child_age)}質問は1文・30文字以内で、子どもが自分で読めるよう
ひらがなとカタカナだけで書き（漢字は使わない）、絵本のように文節ごとに空白を入れてください（「は」「を」「ね」などは前の言葉につける。例:「あかい くもさん、どこ いくの？」）。
例:「ねこさん、ふうせん もって どこへ いくのかな？」
「すてきな え」などのほめ言葉から始めず、絵の中の1つを指さすように聞いてください。
{SPEECH_RULE}
regions には、主な要素（最大5個）それぞれの名前（ひらがな）と、
絵の中の位置 box_2d [ymin, xmin, ymax, xmax]（0〜1000）を入れてください。
先頭には、必ず主役（顔のある人・動物・のりものなど、お話の中心になるもの）を入れます。空・地面・草・太陽は後ろにします。
{_avoid_rule(child_avoid)}
""".strip()
        system = (
            "あなたは3〜8歳の子どもの絵を大切に受け止める日本語の絵本作家です。"
            "絵にないものを断定せず、怖い・暴力的・性的な内容を避けてください。"
        )
        result = self._generate_json(
            [
                types.Part.from_bytes(data=image_bytes, mime_type=media_type),
                prompt,
            ],
            system,
            PictureAnalysis,
        )
        result["regions"] = clean_regions(result.get("regions"))
        fill_speech(result, ("question_speech", "question"))
        result["ai_mode"] = "gemini"
        return result

    def generate_story(
        self,
        image_description: str,
        child_reply: str,
        child_name: str = "きみ",
        experience_mode: str = "day",
        *,
        child_age: int | None = None,
        child_likes: str = "",
        child_avoid: str = "",
        today_note: str = "",
        conversation: list[dict[str, str]] | None = None,
        focus_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        labels = [_clean_note(x, 20) for x in (focus_labels or []) if _clean_note(x, 20)][:5]
        if not self.is_live:
            return self._finish_story(self._demo_story(experience_mode), labels)
        return self._finish_story(
            self._live_story(
                image_description, child_reply, child_name, experience_mode,
                child_age=child_age, child_likes=child_likes, child_avoid=child_avoid,
                today_note=today_note, conversation=conversation, labels=labels,
            ),
            labels,
        )

    @staticmethod
    def _finish_story(story: dict[str, Any], labels: list[str]) -> dict[str, Any]:
        story["scenes"] = clean_scenes(story.get("scenes"), labels)
        if not story["scenes"]:
            raise MultimodalAIError("物語の場面がありませんでした")
        # 保存や寝る前モードでは、場面をつないだ文を使う
        story["narration"] = "".join(scene["text"] for scene in story["scenes"])
        story["character_line"] = _strip_outer_quotes(story["character_line"])
        story["character_line_speech"] = _strip_outer_quotes(
            str(story.get("character_line_speech") or "")
        )
        fill_speech(
            story,
            ("title_speech", "title"),
            ("character_line_speech", "character_line"),
        )
        choices = story.get("choices") or []
        if len(choices) >= 2:
            # 文字が読めなくても選べるように、ボタンの色で言う（左がオレンジ、右が水色）
            line = str(story.get("choices_speech") or "")
            if not 0 <= line.find("オレンジ") < line.find("水色"):
                story["choices_speech"] = choices_line(choices)
        return story

    @staticmethod
    def _demo_story(experience_mode: str) -> dict[str, Any]:
        if experience_mode == "bedtime":
            return {
                "title": "おつきさまと おやすみ",
                "scenes": [
                    {"text": "やさしい月の光が、みんなを静かに包みました。", "focus": WHOLE_PICTURE},
                    {"text": "今日の冒険を思い出しながら、ゆっくり目を閉じます。", "focus": WHOLE_PICTURE},
                    {"text": "続きは夢の中で会いましょう。", "focus": WHOLE_PICTURE},
                ],
                "character_line": "おやすみ。また夢の中で会おうね。",
                "next_question": "画面を閉じて、今日いちばん楽しかったことを話そう。",
                "choices": ["おやすみを言う", "深呼吸をする"],
                "ai_mode": "demo_fallback",
            }
        return {
            "title": "あかいくるまのぼうけん",
            "scenes": [
                {"text": "赤い車は、子どもが教えてくれた場所を目指して走り出しました。", "focus": WHOLE_PICTURE},
                {"text": "大きなお山が見えてきました。", "focus": WHOLE_PICTURE},
                {"text": "風がやさしく背中を押します。", "focus": WHOLE_PICTURE},
            ],
            "character_line": "ブーブー！ 一緒に冒険へ出発しよう！",
            "next_question": "お山に着いたら、何をして遊ぶのかな？",
            "choices": ["森の道へ進む", "川の音を探す"],
            "ai_mode": "demo_fallback",
        }

    def _live_story(
        self,
        image_description: str,
        child_reply: str,
        child_name: str,
        experience_mode: str,
        *,
        child_age: int | None,
        child_likes: str,
        child_avoid: str,
        today_note: str,
        conversation: list[dict[str, str]] | None,
        labels: list[str],
    ) -> dict[str, Any]:
        profile = child_profile_block(
            child_name=child_name,
            child_age=child_age,
            child_likes=child_likes,
            child_avoid=child_avoid,
            today_note=today_note,
        )
        conversation_block = ""
        if conversation:
            lines = "\n".join(
                f"AI: {_clean_note(t.get('ai'), 120)} / 子ども: {_clean_note(t.get('child'), 120)}"
                for t in conversation[:4]
            )
            conversation_block = (
                "\n絵を見ながらした会話（子どもの答えを、できるだけ全部お話に生かしてください）:\n"
                + lines
            )
        mode_instruction = (
            """
これは就寝前の読み聞かせです。
興奮する冒険、勝敗、驚かせる展開、次の画面操作を促す表現を避けてください。
静かな情景と安心できる結末にし、最後は眠りや親子の短い会話へつなげてください。
next_questionは画面を閉じた後にできる、穏やかな親子の会話を1つだけ提案してください。
""".strip()
            if experience_mode == "bedtime"
            else """
日中の親子体験です。
next_question だけで、画面を置いたあとにすること（下の指示のとおり）へつなげてください。
物語・場面・choices には、その活動を入れないでください。
""".strip()
        )
        prompt = f"""
絵の観察結果:
{image_description}

{child_name}の返答:
{child_reply}
{conversation_block}

この子のこと:
{profile}

返答のアイデアを物語の中心に置いて、物語を作ってください。
「この子のこと」は返答よりも優先しないでください。
{CORRECTION_RULE}
これは紙芝居です。{_length_guide(child_age, experience_mode == "bedtime")}
各場面の focus には、その場面で大きく見せる絵の要素を、次の名前から1つ選んでください:
{"、".join(labels + [WHOLE_PICTURE])}
最初と最後の場面は「{WHOLE_PICTURE}」にし、間の場面は、文に出てくる要素を選んで、前の場面と変えてください。
{SPEECH_RULE}
ひらがな中心の題名、場面、キャラクターのセリフ、
next_question（{NEXT_STYLE_BEDTIME if experience_mode == "bedtime" else next_style(today_note)}）を作ってください。
題名は「〇〇の だいぼうけん」「ふしぎな 〇〇」のような型にせず、お話の中の具体的なもの・言葉から付けてください。
キャラクターのセリフは、決まり文句のほめ言葉やまとめにせず、その場面でその子が言いそうな、短い本音にしてください。
{STORY_STYLE}
日中モード用に、子どもがどちらを選んでも安全で前向きな結末へ進める
短い選択肢を2つ作ってください。選択肢は互いに異なる行動にしてください。
選択肢は、最後の場面のすぐあとに、お話の登場人物がすることです（絵を描く・家族に話すなど、読んでいる子どもがすることにはしない）。
どちらも、子どもがまねをしても危なくないことにします。
それぞれ12文字以内、ひらがなとカタカナだけで、文節ごとに空白を入れてください。

利用モード:
{mode_instruction}
""".strip()
        system = (
            "あなたは3〜8歳向けの日本語絵本作家です。"
            "子どもの返答を尊重し、難しい漢字、暴力、恐怖、差別、"
            "性的内容、危険行為を避けて前向きな物語を作ってください。"
        )
        result = self._generate_json(prompt, system, GeneratedStory)
        result["ai_mode"] = "gemini"
        return result

    def chat_turn(
        self,
        *,
        image_description: str,
        history: list[dict[str, str]],
        child_name: str = "きみ",
        child_age: int | None = None,
        child_likes: str = "",
        child_avoid: str = "",
        max_turns: int = 3,
    ) -> dict[str, Any]:
        """子どもの答えを受け止め、次の質問をする（最後はお話へつなぐ）。

        history は [{"ai": 質問, "child": 答え}, ...]。最後の要素が今の答え。
        """
        answered = len(history)
        last_turn = answered >= max_turns
        name = _clean_note(child_name, 20) or "きみ"
        if not self.is_live:
            if last_turn:
                return {"reaction": "よし、えほんに しちゃおう。", "next_question": "", "done": True, "ai_mode": "demo_fallback"}
            return {"reaction": "うんうん、そっか。", "next_question": f"{name}は、なに いろが すき？", "done": False, "ai_mode": "demo_fallback"}

        talk = "\n".join(
            f"AI: {_clean_note(t.get('ai'), 120)}\n子ども: {_clean_note(t.get('child'), 120) or '（だまっている）'}"
            for t in history
        )
        profile = child_profile_block(
            child_name=name, child_age=child_age,
            child_likes=child_likes, child_avoid=child_avoid,
        )
        if last_turn:
            goal = (
                "これが最後です。reaction で答えを受け止め、"
                "「よし、えほんに しちゃおう」のように、お話づくりへつなぐ一言で終えてください。"
                "next_question は空文字、done は true にしてください。"
            )
        else:
            goal = (
                "reaction で答えを短く受け止め（答えの言葉を少しくり返す）、"
                "next_question で絵やお話をふくらませる質問を1つしてください。"
                "小さい子が答えやすいよう、「あか と あお、どっちが すき？」のような"
                "2つから選べる質問や、「なんて いってると おもう？」のような短い質問にします。"
                "done は false にしてください。"
            )
        prompt = f"""
絵の観察結果:
{_clean_note(image_description, 300)}

この子のこと:
{profile}

これまでの会話:
{talk}

{goal}
子どもの答えがよく分からないときや、だまっているときは、責めずに
「じゃあ ○○かな？」と、ひとつ案を出して助けてください。
reaction は、子どもが言った言葉をそのまま入れて受け止めてください（例:「あかい ふうせん かあ。とおくまで とびそう」）。
字が読めない子も多いので、声で聞いて「ちゃんと伝わった」と分かるようにするためです。
reaction と next_question は、それぞれ25文字以内。子どもが自分で読めるよう、ひらがなとカタカナだけで書き（漢字は使わない）、絵本のように文節ごとに空白を入れてください（「は」「を」「ね」などは前の言葉につける）。
{TALK_STYLE}
""".strip()
        system = (
            "あなたは小さな子どもと絵を見ながらおしゃべりする、絵本のキャラクターです。"
            "ちょっとのんびりしていて、思ったことをそのまま口にする、子どもの友だちです。"
            "名前・住所・園や学校・家族の情報など、個人のことは絶対に聞かないでください。"
            "怖い話、暴力、危険なこと、買い物やアプリの誘導はしないでください。"
            "子どもが何を言っても否定せず、たのしい方向へつなげてください。"
        )
        result = self._generate_json(prompt, system, ChatTurn, model=self.chat_model)
        result["reaction"] = _strip_outer_quotes(result["reaction"])
        result["speech"] = self.to_speech(
            " ".join(x for x in (result["reaction"], result["next_question"]) if x)
        )
        result["next_question"] = "" if last_turn else _strip_outer_quotes(result["next_question"])
        result["done"] = bool(last_turn or result.get("done"))
        if not result["done"] and not result["next_question"]:
            result["done"] = True
        result["ai_mode"] = "gemini"
        return result

    def tale_react(
        self,
        *,
        tale_title: str,
        story_so_far: str,
        question: str,
        answer: str,
        child_name: str = "きみ",
        child_age: int | None = None,
        child_avoid: str = "",
    ) -> dict[str, str]:
        """昔話の途中で、子どもの予想を受け止める（答えは明かさない）。"""
        answer = _clean_note(answer, 120)
        if not self.is_live:
            text = f"{answer}かも！ つづきを みてみよう。" if answer else "どうなるかな？ つづきを みてみよう。"
            return {"reaction": text, "speech": text}
        prompt = f"""
おはなし: {tale_title}
ここまで: {_clean_note(story_so_far, 400)}
問いかけ: {question}
{_clean_note(child_name, 20) or "きみ"}の予想: {answer or "（だまっている）"}
{_age_guide(child_age)}

予想を、子どもの言葉をそのまま入れて受け止めてください（例:「ドラゴンが でてくる？ もし でてきたら にげちゃうかも」。例の言葉はそのまま使わない）。
正解かどうかは言わず、本当のお話の続きも明かさないでください。
最後は「どうなるかな」「めくって みよう」など、毎回ちがう言い方で続きへつなげてください。
30文字以内。ひらがなとカタカナだけで、絵本のように文節ごとに空白を入れてください。
{TALK_STYLE}
{_avoid_rule(child_avoid)}
""".strip()
        system = (
            "あなたは小さな子どもと並んで紙芝居を見ている、絵本のキャラクターです。子どもの友だちとして話します。"
            "どんな予想も否定せず、個人のことは聞かず、怖いことや危ないことは言いません。"
        )
        result = self._generate_json(prompt, system, TaleReaction, model=self.chat_model)
        reaction = _strip_outer_quotes(result["reaction"])
        return {"reaction": reaction, "speech": self.to_speech(reaction)}

    def tale_ending(
        self,
        *,
        tale_title: str,
        setup: str,
        question: str,
        answer: str,
        predictions: list[dict[str, str]] | None = None,
        child_name: str = "きみ",
        child_age: int | None = None,
        child_avoid: str = "",
    ) -> dict[str, Any]:
        """昔話の山場から先を、子どもが考えたとおりのお話にする。"""
        answer = _clean_note(answer, 120)
        if not self.is_live:
            idea = answer or "みんなで なかよく"
            return {
                "scenes": [
                    {"text": f"{idea}。", "speech": f"{idea}。"},
                    {"text": "みんな にっこり、おしまい。", "speech": "みんなにっこり、おしまい。"},
                ],
                "next_prompt": "スマホを おいて、きみの おはなしの えを かいてみよう。",
                "ai_mode": "demo_fallback",
            }
        guesses = "\n".join(
            f"- {_clean_note(p.get('question'), 80)} → {_clean_note(p.get('answer'), 80) or '（だまっていた）'}"
            for p in (predictions or [])[:4]
        )
        prompt = f"""
おはなし: {tale_title}
ここまでのあらすじ: {_clean_note(setup, 300)}
問いかけ: {question}
子どもが考えた続き: {answer or "（だまっていた。やさしく みんなが なかよくなる続きにする）"}
途中でした予想:
{guesses or "なし"}

この子のこと:
{child_profile_block(child_name=child_name, child_age=child_age, child_avoid=child_avoid)}

子どもが考えた続きを、そのまま物語の中心にして、2〜3枚の場面で気持ちよく完結させてください。
元のお話の結末に直さないでください。子どもの考えが主役です。
市販の絵本の訳文にある言い回し（「うんとこしょ」「どっこいしょ」など）は使わず、別のかけ声にしてください。
最後の場面は、子どもの考えから生まれた、ちょっとおかしい・ほっとする具体的な場面で終えてください。
next_prompt: {NEXT_STYLE}
text と next_prompt はひらがなとカタカナだけで、絵本のように文節ごとに空白を入れてください。
{STORY_STYLE}
{SPEECH_RULE}
""".strip()
        system = (
            "あなたは3〜6歳向けの日本語の紙芝居作家です。子どもの考えを肯定し、"
            "暴力、恐怖、差別、性的内容、危険行為、課金や次のコンテンツへの誘導を避け、1話で必ず完結させます。"
        )
        result = self._generate_json(prompt, system, TaleEnding)
        scenes = []
        for scene in result.get("scenes") or []:
            text = str(scene.get("text") or "").strip()
            if text:
                scenes.append({"text": text, "speech": str(scene.get("speech") or "").strip() or text})
        if not scenes:
            raise MultimodalAIError("続きの場面がありませんでした")
        return {"scenes": scenes[:3], "next_prompt": result["next_prompt"], "ai_mode": "gemini"}

    def continue_story(
        self,
        *,
        title: str,
        story_text: str,
        selected_choice: str,
        child_name: str = "きみ",
        child_age: int | None = None,
        child_avoid: str = "",
        today_note: str = "",
    ) -> dict[str, Any]:
        if not self.is_live:
            return {
                "narration": (
                    f"{child_name}が「{selected_choice}」を選ぶと、"
                    "景色がきらりと輝き、みんなは笑顔で家へ帰りました。"
                ),
                "character_line": "きみが選んだから、このお話になったんだね！",
                "next_question": "スマホを置いて、選んだ場面を絵に描いてみよう。",
                "ai_mode": "demo_fallback",
            }

        prompt = f"""
題名:
{title}

ここまでの物語:
{story_text}

{child_name}が選んだ行動:
{selected_choice}

この子のこと:
{child_profile_block(child_name=child_name, child_age=child_age, child_avoid=child_avoid)}

この選択を物語上の出来事として明確に反映し、{_ending_length(child_age)}（空白は数えない）で完結してください。
選んだことをする → そこで何かが起きる → 終わり、の順にし、ここまでの文をくり返さないでください。
キャラクターの最後の短いセリフ（決まり文句のほめ言葉やまとめにしない）と、
next_question（{next_style(today_note)}）を作ってください。
{STORY_STYLE}
{SPEECH_RULE}
""".strip()
        system = (
            "あなたは3〜8歳向けの日本語インタラクティブ絵本作家です。"
            "子どもの選択を肯定し、暴力、恐怖、差別、性的内容、危険行為、"
            "課金や次のコンテンツへの誘導を避け、1話で必ず完結させてください。"
        )
        result = self._generate_json(prompt, system, GeneratedEnding)
        result["ai_mode"] = "gemini"
        result["character_line"] = _strip_outer_quotes(result["character_line"])
        result["character_line_speech"] = _strip_outer_quotes(
            str(result.get("character_line_speech") or "")
        )
        return fill_speech(
            result,
            ("narration_speech", "narration"),
            ("character_line_speech", "character_line"),
        )

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
        media_type: str = "audio/webm",
    ) -> str:
        del filename  # Gemini receives inline bytes and MIME type.
        # iPhone の録音は MP4。種類が正しく届かないことがあるので、中身の先頭で決める
        if audio_bytes[4:8] == b"ftyp":
            media_type = "audio/mp4"
        if not self.is_live:
            raise MultimodalAIError(
                "音声認識にはGEMINI_API_KEYが必要です。返答を文字で入力してください。"
            )
        try:
            response = self.client.models.generate_content(
                model=self.transcription_model,
                config=types.GenerateContentConfig(**self._thinking(self.transcription_model)),
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=media_type),
                    (
                        "この録音に含まれる日本語の発話だけを、"
                        "説明や引用符を付けず正確に文字起こししてください。"
                    ),
                ],
            )
            text = response.text.strip()
            if not text:
                raise MultimodalAIError("録音から発話を認識できませんでした")
            return text
        except MultimodalAIError:
            raise
        except Exception as exc:
            raise MultimodalAIError(
                f"Gemini音声認識の呼び出しに失敗しました: {exc}"
            ) from exc


__all__ = [
    "GeneratedStory",
    "GeneratedEnding",
    "MultimodalAIError",
    "MultimodalAIService",
    "ChatTurn",
    "PictureAnalysis",
    "child_profile_block",
    "choices_line",
]
