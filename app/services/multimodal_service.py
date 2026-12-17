"""Gemini-backed image understanding, audio transcription, and story generation."""

from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class PictureAnalysis(BaseModel):
    image_description: str = Field(description="絵の客観的な説明")
    objects: list[str] = Field(description="絵に見える主な要素、最大5個")
    mood: str = Field(description="絵から感じる雰囲気")
    question: str = Field(description="子どもの想像を促す、やさしい質問")


class GeneratedStory(BaseModel):
    title: str = Field(description="ひらがな中心の短い題名")
    narration: str = Field(description="子どもの返答を反映した地の文")
    character_line: str = Field(description="絵のキャラクターの明るいセリフ")
    next_question: str = Field(description="現実の創作活動につなぐ質問")
    choices: list[str] = Field(
        min_length=2,
        max_length=2,
        description="物語の結末を変える、短く安全な2つの選択肢",
    )


class GeneratedEnding(BaseModel):
    narration: str = Field(description="選択を反映した2〜3文の結末")
    character_line: str = Field(description="キャラクターの最後の短いセリフ")
    next_question: str = Field(description="画面外の親子活動へつなぐ一言")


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


def _age_guide(age: int | None) -> str:
    if age is None:
        return "3〜8歳の子どもにわかる言葉で書いてください。"
    if age <= 3:
        return (
            f"{age}さいの子です。1文を短くし、ひらがなだけで、"
            "同じ言葉や音のくり返しを入れてください。物語は3文にしてください。"
        )
    if age <= 5:
        return (
            f"{age}さいの子です。ひらがな中心のやさしい言葉で、"
            "物語は3〜4文にしてください。"
        )
    return (
        f"{age}さいの子です。少しだけ長めの4〜5文にし、"
        "ちいさな「なぜだろう？」を1つ入れてもかまいません。"
    )


def child_profile_block(
    *,
    child_name: str,
    child_age: int | None = None,
    child_likes: str = "",
    child_avoid: str = "",
    today_note: str = "",
) -> str:
    """「この子のこと」を、AIへの指示に変える。空の項目は書かない。"""
    lines = [f"呼び名: {_clean_note(child_name, 20) or 'きみ'}", _age_guide(child_age)]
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
        self.api_key_configured = bool(os.getenv("GEMINI_API_KEY"))
        self.client = client
        if self.client is None and self.api_key_configured:
            self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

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

    def _generate_json(
        self,
        contents: list[Any] | str,
        system_instruction: str,
        schema: type[BaseModel],
    ) -> dict[str, Any]:
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=schema,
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
    ) -> dict[str, Any]:
        if not self.is_live:
            return {
                "image_description": "赤い乗りものが、明るい世界を進んでいる絵",
                "objects": ["赤い乗りもの", "空", "道"],
                "mood": "わくわく",
                "question": f"{child_name}、この赤い乗りものはどこへ行くのかな？",
                "ai_mode": "demo_fallback",
            }

        prompt = f"""
この子どもの絵を観察してください。
色、形、配置など実際に見えるものを2文以内で説明し、主な要素を最大5個、
雰囲気を短くまとめてください。最後に、{child_name}の意図を否定せず、
絵の続きを自由に想像してもらう質問を1つ作ってください。
{_age_guide(child_age)}質問は1文で、答えやすくしてください。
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
    ) -> dict[str, Any]:
        if not self.is_live:
            if experience_mode == "bedtime":
                return {
                    "title": "おつきさまと おやすみ",
                    "narration": (
                        "やさしい月の光が、みんなを静かに包みました。"
                        "今日の冒険を思い出しながら、ゆっくり目を閉じます。"
                        "続きは夢の中で会いましょう。"
                    ),
                    "character_line": "おやすみ。また夢の中で会おうね。",
                    "next_question": "画面を閉じて、今日いちばん楽しかったことを話そう。",
                    "choices": ["おやすみを言う", "深呼吸をする"],
                    "ai_mode": "demo_fallback",
                }
            return {
                "title": "あかいくるまのぼうけん",
                "narration": (
                    "赤い車は、子どもが教えてくれた場所を目指して、"
                    "大きなお山へ走り出しました。風がやさしく背中を押します。"
                ),
                "character_line": "ブーブー！ 一緒に冒険へ出発しよう！",
                "next_question": "お山に着いたら、何をして遊ぶのかな？",
                "choices": ["森の道へ進む", "川の音を探す"],
                "ai_mode": "demo_fallback",
            }

        profile = child_profile_block(
            child_name=child_name,
            child_age=child_age,
            child_likes=child_likes,
            child_avoid=child_avoid,
            today_note=today_note,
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
最後は、絵を描く・家族に話すなど画面外の創作活動へつなげてください。
""".strip()
        )
        prompt = f"""
絵の観察結果:
{image_description}

{child_name}の返答:
{child_reply}

この子のこと:
{profile}

返答のアイデアを物語の中心に置き、短い物語を作ってください。
「この子のこと」は返答よりも優先しないでください。
ひらがな中心の題名、地の文、キャラクターの明るいセリフ、
現実の親子活動につなぐ質問を作ってください。
日中モード用に、子どもがどちらを選んでも安全で前向きな結末へ進める
短い選択肢を2つ作ってください。選択肢は互いに異なる行動にしてください。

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
        result["character_line"] = _strip_outer_quotes(result["character_line"])
        return result

    def continue_story(
        self,
        *,
        title: str,
        story_text: str,
        selected_choice: str,
        child_name: str = "きみ",
        child_age: int | None = None,
        child_avoid: str = "",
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

この選択を物語上の出来事として明確に反映し、2〜3文で気持ちよく完結してください。
キャラクターの最後の短いセリフと、スマホを置いた後にできる親子活動を1つ作ってください。
""".strip()
        system = (
            "あなたは3〜8歳向けの日本語インタラクティブ絵本作家です。"
            "子どもの選択を肯定し、暴力、恐怖、差別、性的内容、危険行為、"
            "課金や次のコンテンツへの誘導を避け、1話で必ず完結させてください。"
        )
        result = self._generate_json(prompt, system, GeneratedEnding)
        result["ai_mode"] = "gemini"
        result["character_line"] = _strip_outer_quotes(result["character_line"])
        return result

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
        media_type: str = "audio/webm",
    ) -> str:
        del filename  # Gemini receives inline bytes and MIME type.
        if not self.is_live:
            raise MultimodalAIError(
                "音声認識にはGEMINI_API_KEYが必要です。返答を文字で入力してください。"
            )
        try:
            response = self.client.models.generate_content(
                model=self.transcription_model,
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
    "PictureAnalysis",
    "child_profile_block",
]
