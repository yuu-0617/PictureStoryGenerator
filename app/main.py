import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from io import BytesIO
import json
import logging
import os
import time
from pathlib import Path
from typing import Literal
from uuid import uuid4
import wave

from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, RedirectResponse
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

from app.services.multimodal_service import (  # noqa: E402
    MultimodalAIError,
    MultimodalAIService,
    choices_line,
)
from app.services.account_service import (  # noqa: E402
    AccountConflictError,
    AccountService,
    AuthenticationError,
    BetaInviteError,
    UsageLimitError,
)
from app.services.product_data_service import (  # noqa: E402
    AnalysisNotFoundError,
    BookNotFoundError,
    ConsentNotFoundError,
    ProductDataService,
)
from app.services.tts_service import AivisSpeechError, create_tts_service  # noqa: E402

STATIC_DIR = PROJECT_ROOT / "static"
DATA_DIR = Path(
    os.getenv("APP_DATA_DIR", str(PROJECT_ROOT / "data"))
).resolve()
AUDIO_DIR = Path(
    os.getenv("APP_AUDIO_DIR", str(STATIC_DIR / "audio"))
).resolve()
AUDIO_URL_PREFIX = os.getenv(
    "AUDIO_URL_PREFIX", "/static/audio"
).rstrip("/")
DATA_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


async def _sweep_audio_forever() -> None:
    """使い終わった声を1時間ごとに片づける（作ってから1日たったもの）。"""
    while True:
        try:
            await run_in_threadpool(product_data_service.sweep_audio)
        except Exception:  # noqa: BLE001 - 片づけの失敗でアプリを止めない
            logger.warning("古い声を片づけられませんでした", exc_info=True)
        await asyncio.sleep(3600)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    # 手元の static/audio は開発中のファイルなので触らない（本番は別の場所に置いている）
    sweeper = (
        asyncio.create_task(_sweep_audio_forever())
        if AUDIO_URL_PREFIX != "/static/audio"
        else None
    )
    yield
    if sweeper:
        sweeper.cancel()


app = FastAPI(title="Picture Story Generator API", version="0.5.0", lifespan=_lifespan)
tts_service = create_tts_service()
multimodal_service = MultimodalAIService()
BETA_INVITE_REQUIRED = os.getenv(
    "BETA_INVITE_REQUIRED", "true"
).lower() in {"1", "true", "yes"}
BETA_ENROLLMENT_OPEN = os.getenv(
    "BETA_ENROLLMENT_OPEN", "true"
).lower() in {"1", "true", "yes"}
BETA_TERMS_VERSION = os.getenv(
    "BETA_TERMS_VERSION", "beta-2026-12-22"
)
account_service = AccountService(
    database_path=DATA_DIR / "app.db",
    require_invite=BETA_INVITE_REQUIRED,
)
product_data_service = ProductDataService(
    database_path=DATA_DIR / "app.db",
    media_root=DATA_DIR / "media",
    audio_root=AUDIO_DIR,
)
SESSION_COOKIE = "psg_guardian_session"
logger = logging.getLogger("ehon")

# AIや読み上げの失敗は、技術的な中身をログにだけ残し、画面にはやさしい言葉で返す
FRIENDLY_AI_ERROR = "うまくお話を作れませんでした。少し待ってから、もう一度お試しください。"
FRIENDLY_LISTEN_ERROR = "声をうまく聞き取れませんでした。もう一度話すか、文字で入力してください。"
FRIENDLY_VOICE_ERROR = "読み上げの声を作れませんでした。少し待ってから、もう一度お試しください。"


def _friendly(status_code: int, message: str, exc: Exception) -> HTTPException:
    logger.warning("%s: %s", type(exc).__name__, exc)
    return HTTPException(status_code=status_code, detail=message)
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "").lower() in {"1", "true", "yes"}


class SceneOut(BaseModel):
    text: str
    focus: str
    audio_url: str


class StoryResponse(BaseModel):
    book_id: str
    title: str
    # 紙芝居: 題名の声、場面ごとの文・絵の寄せ先・声、選ぶときの声
    scenes: list[SceneOut] = Field(default_factory=list)
    audio_url_title: str | None = None
    audio_url_choices: str | None = None
    story_text: str
    character_line: str
    child_reply: str
    audio_url_narrator: str | None = None
    audio_url_character: str | None = None
    audio_url_full: str | None = None
    next_action_prompt: str | None = None
    ai_mode: str
    experience_mode: Literal["day", "bedtime"]
    choices: list[str]


class ChatTurnItem(BaseModel):
    ai: str = Field(default="", max_length=200)
    child: str = Field(default="", max_length=200)


MAX_CHAT_TURNS = 3


class ChatTurnRequest(BaseModel):
    consent_id: str
    analysis_id: str
    image_description: str = Field(max_length=600)
    # 最後の要素が、いま子どもが答えたもの
    history: list[ChatTurnItem] = Field(min_length=1, max_length=MAX_CHAT_TURNS)
    child_name: str = "きみ"
    child_age: int | None = Field(default=None, ge=2, le=9)
    child_likes: str = Field(default="", max_length=60)
    child_avoid: str = Field(default="", max_length=60)


class ChatTurnResponse(BaseModel):
    speech: str
    reaction: str
    next_question: str
    done: bool
    ai_mode: str


class StoryRequest(BaseModel):
    consent_id: str
    analysis_id: str
    image_description: str
    child_reply: str
    child_name: str = "きみ"
    experience_mode: Literal["day", "bedtime"] = "day"
    # 「この子のこと」: 保護者が入れる。ブラウザにだけ保存し、サーバーには残さない。
    child_age: int | None = Field(default=None, ge=2, le=9)
    child_likes: str = Field(default="", max_length=60)
    child_avoid: str = Field(default="", max_length=60)
    today_note: str = Field(default="", max_length=60)
    # 絵を見ながらした会話（おしゃべり画面から）。サーバーには保存しない
    conversation: list[ChatTurnItem] = Field(default_factory=list, max_length=MAX_CHAT_TURNS)
    # 絵の要素の名前（紙芝居で、場面ごとにどこへ寄るか選ぶため）
    focus_labels: list[str] = Field(default_factory=list, max_length=5)
    voice: Literal["Puck", "Achernar"] | None = None


class StoryContinuationRequest(BaseModel):
    consent_id: str
    book_id: str
    selected_choice: str
    child_name: str = "きみ"
    child_age: int | None = Field(default=None, ge=2, le=9)
    child_avoid: str = Field(default="", max_length=60)
    today_note: str = Field(default="", max_length=60)  # 最後のひとことに使うだけ。残さない
    voice: Literal["Puck", "Achernar"] | None = None


class StoryContinuationResponse(BaseModel):
    selected_choice: str
    ending_text: str
    character_line: str
    next_action_prompt: str
    audio_url_narrator: str
    ai_mode: str


class TTSRequest(BaseModel):
    text: str = Field(max_length=300)
    voice: Literal["Puck", "Achernar"] | None = None
    role: Literal["narrator", "character"] = "narrator"


class ConsentRequest(BaseModel):
    guardian_confirmed: bool
    policy_version: str
    purposes: list[str]


class AuthRequest(BaseModel):
    email: str
    password: str
    invite_code: str | None = None
    terms_accepted: bool = False
    terms_version: str | None = None


class GuardianSettingsRequest(BaseModel):
    daily_book_limit: int
    daily_screen_minutes: int
    bedtime_start: str
    timezone: str = "Asia/Tokyo"


class ScreenUsageRequest(BaseModel):
    seconds: int


class PasswordConfirmationRequest(BaseModel):
    password: str


async def current_guardian(request: Request) -> dict[str, str]:
    try:
        guardian = await run_in_threadpool(
            account_service.authenticate,
            request.cookies.get(SESSION_COOKIE),
        )
    except AuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    _audio_owner.set(guardian["id"])
    return guardian


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=30 * 24 * 60 * 60,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="strict",
        path="/",
    )


@app.get("/", include_in_schema=False)
def read_root():
    return RedirectResponse("/static/app.html", status_code=307)


@app.get("/api/v1/health")
async def system_health():
    try:
        tts = await run_in_threadpool(tts_service.health)
    except AivisSpeechError as exc:
        tts = {"status": "error", "message": str(exc)}
    return {
        "status": (
            "ready"
            if tts.get("status") == "ok" and multimodal_service.is_live
            else "demo_ready"
        ),
        "multimodal_ai": multimodal_service.health(),
        "tts": tts,
        "beta": {
            "enrollment_open": BETA_ENROLLMENT_OPEN,
            "invite_required": BETA_INVITE_REQUIRED,
            "terms_version": BETA_TERMS_VERSION,
        },
    }


@app.get("/api/v1/beta/status")
async def beta_status():
    return {
        "name": "おやこ絵本 プライベートベータ",
        "enrollment_open": BETA_ENROLLMENT_OPEN,
        "invite_required": BETA_INVITE_REQUIRED,
        "terms_version": BETA_TERMS_VERSION,
        "terms_url": "/static/terms.html",
        "privacy_url": "/static/privacy.html",
        "guide_url": "/static/beta-guide.html",
    }


@app.get("/api/v1/tts/health")
async def tts_health():
    try:
        return await run_in_threadpool(tts_service.health)
    except AivisSpeechError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/auth/register", status_code=201)
async def register_guardian(request: AuthRequest, response: Response):
    if not BETA_ENROLLMENT_OPEN:
        raise HTTPException(
            status_code=503,
            detail="現在、新規ベータ登録を一時停止しています",
        )
    if not request.terms_accepted:
        raise HTTPException(
            status_code=422,
            detail="利用規約とプライバシーポリシーへの同意が必要です",
        )
    if request.terms_version != BETA_TERMS_VERSION:
        raise HTTPException(
            status_code=409,
            detail="規約が更新されました。内容を再確認してください",
        )
    try:
        guardian, token = await run_in_threadpool(
            account_service.register,
            request.email,
            request.password,
            invite_code=request.invite_code,
            terms_version=BETA_TERMS_VERSION,
        )
    except AccountConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except BetaInviteError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _set_session_cookie(response, token)
    return {
        "guardian": guardian,
        "settings": await run_in_threadpool(
            account_service.get_settings, guardian["id"]
        ),
        "usage": await run_in_threadpool(
            account_service.get_usage, guardian["id"]
        ),
    }


@app.post("/api/v1/auth/login")
async def login_guardian(request: AuthRequest, response: Response):
    try:
        guardian, token = await run_in_threadpool(
            account_service.login, request.email, request.password
        )
    except (AuthenticationError, ValueError) as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    _set_session_cookie(response, token)
    return {
        "guardian": guardian,
        "settings": await run_in_threadpool(
            account_service.get_settings, guardian["id"]
        ),
        "usage": await run_in_threadpool(
            account_service.get_usage, guardian["id"]
        ),
    }


@app.post("/api/v1/auth/logout")
async def logout_guardian(request: Request, response: Response):
    await run_in_threadpool(
        account_service.logout, request.cookies.get(SESSION_COOKIE)
    )
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"status": "logged_out"}


@app.delete("/api/v1/auth/account")
async def delete_guardian_account(
    request: PasswordConfirmationRequest,
    response: Response,
    guardian: dict = Depends(current_guardian),
):
    try:
        await run_in_threadpool(
            account_service.verify_password,
            guardian["id"],
            request.password,
        )
    except AuthenticationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    await run_in_threadpool(
        product_data_service.withdraw_all_for_guardian, guardian["id"]
    )
    await run_in_threadpool(account_service.delete_account, guardian["id"])
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"status": "account_deleted"}


@app.get("/api/v1/auth/me")
async def guardian_me(guardian: dict = Depends(current_guardian)):
    return {
        "guardian": guardian,
        "settings": await run_in_threadpool(
            account_service.get_settings, guardian["id"]
        ),
        "usage": await run_in_threadpool(
            account_service.get_usage, guardian["id"]
        ),
    }


@app.put("/api/v1/settings")
async def update_guardian_settings(
    request: GuardianSettingsRequest,
    guardian: dict = Depends(current_guardian),
):
    try:
        return await run_in_threadpool(
            account_service.update_settings,
            guardian["id"],
            daily_book_limit=request.daily_book_limit,
            daily_screen_minutes=request.daily_screen_minutes,
            bedtime_start=request.bedtime_start,
            timezone=request.timezone,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/v1/usage/today")
async def today_usage(guardian: dict = Depends(current_guardian)):
    return await run_in_threadpool(account_service.get_usage, guardian["id"])


@app.post("/api/v1/usage/screen")
async def report_screen_usage(
    request: ScreenUsageRequest,
    guardian: dict = Depends(current_guardian),
):
    try:
        return await run_in_threadpool(
            account_service.add_screen_seconds,
            guardian["id"],
            request.seconds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/consents", status_code=201)
async def create_consent(
    request: ConsentRequest,
    guardian: dict = Depends(current_guardian),
):
    try:
        return await run_in_threadpool(
            product_data_service.create_consent,
            guardian_id=guardian["id"],
            guardian_confirmed=request.guardian_confirmed,
            policy_version=request.policy_version,
            purposes=request.purposes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/v1/consents/{consent_id}")
async def withdraw_consent(
    consent_id: str, guardian: dict = Depends(current_guardian)
):
    try:
        await run_in_threadpool(
            product_data_service.withdraw_consent,
            consent_id,
            guardian["id"],
        )
    except ConsentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "withdrawn", "consent_id": consent_id}


@app.get("/api/v1/books")
async def list_books(
    consent_id: str, guardian: dict = Depends(current_guardian)
):
    try:
        books = await run_in_threadpool(
            product_data_service.list_books, consent_id, guardian["id"]
        )
    except ConsentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"books": books}


@app.delete("/api/v1/books/{book_id}")
async def delete_book(
    book_id: str,
    consent_id: str,
    guardian: dict = Depends(current_guardian),
):
    try:
        await run_in_threadpool(
            product_data_service.delete_book,
            consent_id,
            book_id,
            guardian["id"],
        )
    except ConsentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except BookNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "deleted", "book_id": book_id}


@app.delete("/api/v1/analyses/{analysis_id}")
async def delete_analysis(
    analysis_id: str,
    consent_id: str,
    guardian: dict = Depends(current_guardian),
):
    try:
        await run_in_threadpool(
            product_data_service.delete_analysis,
            consent_id,
            analysis_id,
            guardian["id"],
        )
    except ConsentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "deleted", "analysis_id": analysis_id}


def _audio_path(prefix: str) -> tuple[Path, str]:
    filename = f"{prefix}_{uuid4().hex}.wav"
    return AUDIO_DIR / filename, f"{AUDIO_URL_PREFIX}/{filename}"


CharacterVoice = Literal["Puck", "Achernar"]


# いま声を作っている保護者（current_guardian が入れる）。裏で続ける処理にも引き継がれる
_audio_owner: ContextVar[str | None] = ContextVar("audio_owner", default=None)


async def _own_audio(url: str) -> str:
    """できた声の持ち主を記録する（「すべて削除」で残らず消すため）。"""
    owner = _audio_owner.get()
    if owner:
        await run_in_threadpool(product_data_service.record_audio, owner, url)
    return url


async def _synthesize(text: str, role: str, prefix: str, voice: str | None = None) -> str:
    path, url = _audio_path(prefix)
    try:
        await run_in_threadpool(
            lambda: tts_service.generate_audio(text, path, role, voice=voice)
        )
    except (AivisSpeechError, ValueError) as exc:
        raise _friendly(503, FRIENDLY_VOICE_ERROR, exc) from exc
    return await _own_audio(url)


# 声と声のあいだに入れる無音（秒）。語り手→キャラクターの切り替えが続けて聞こえると、
# 子どもが誰が話しているかを追えない（ユーザーが実際の声で確認、2026-12-17）。
VOICE_GAP_SECONDS = 1.0


def _combine_wav_files(source_urls: list[str], output_path: Path) -> None:
    expected_format: tuple[int, int, int, str] | None = None
    chunks: list[bytes] = []
    params = None
    for url in source_urls:
        source_path = AUDIO_DIR / Path(url).name
        with wave.open(str(source_path), "rb") as audio:
            current_format = (
                audio.getnchannels(),
                audio.getsampwidth(),
                audio.getframerate(),
                audio.getcomptype(),
            )
            if expected_format is None:
                expected_format = current_format
                params = audio.getparams()
            elif current_format != expected_format:
                raise ValueError("音声形式が一致しないため結合できません")
            chunks.append(audio.readframes(audio.getnframes()))
    if params is None:
        raise ValueError("結合する音声がありません")
    channels, sample_width, frame_rate, _ = expected_format
    silence = b"\x00" * int(frame_rate * VOICE_GAP_SECONDS) * channels * sample_width
    with wave.open(str(output_path), "wb") as output:
        output.setparams(params)
        for index, chunk in enumerate(chunks):
            if index:
                output.writeframes(silence)
            output.writeframes(chunk)


async def _combine_story_audio(*audio_urls: str) -> str:
    path, url = _audio_path("full_story")
    try:
        await run_in_threadpool(
            _combine_wav_files,
            list(audio_urls),
            path,
        )
    except (OSError, ValueError, wave.Error) as exc:
        path.unlink(missing_ok=True)
        raise _friendly(503, FRIENDLY_VOICE_ERROR, exc) from exc
    return await _own_audio(url)


@app.post("/api/v1/tts/synthesize")
async def synthesize_speech(
    request: TTSRequest,
    guardian: dict = Depends(current_guardian),
):
    del guardian
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="読み上げる文章を入力してください")
    audio_url = await _synthesize(request.text, request.role, request.role, request.voice)
    speaker, style = tts_service.role_voices[request.role]
    return {
        "status": "success",
        "text": request.text,
        "role": request.role,
        "voice": f"{speaker}/{style}",
        "audio_url": audio_url,
    }


@app.post("/api/v1/analyze-picture")
async def analyze_picture(
    file: UploadFile = File(...),
    child_name: str = Form("きみ"),
    consent_id: str = Form(...),
    child_age: int | None = Form(None, ge=2, le=9),
    child_avoid: str = Form("", max_length=60),
    with_audio: bool = Form(True),
    voice: Literal["Puck", "Achernar"] | None = Form(None),
    experience_mode: Literal["day", "bedtime"] = Form("day"),
    guardian: dict = Depends(current_guardian),
):
    try:
        await run_in_threadpool(
            product_data_service.require_active_consent,
            consent_id,
            guardian["id"],
        )
        await run_in_threadpool(
            lambda: account_service.assert_usage_allowed(
                guardian["id"], night=experience_mode == "bedtime"
            )
        )
    except ConsentNotFoundError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except UsageLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    media_type = file.content_type or ""
    if media_type not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
        raise HTTPException(status_code=415, detail="JPEG、PNG、WebP、GIFを選んでください")
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=422, detail="画像ファイルが空です")
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="画像は10MB以下にしてください")
    expected_format = {
        "image/jpeg": "JPEG",
        "image/png": "PNG",
        "image/webp": "WEBP",
        "image/gif": "GIF",
    }[media_type]
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format != expected_format:
                raise HTTPException(
                    status_code=415,
                    detail="画像の内容とファイル形式が一致しません",
                )
            if image.width * image.height > 20_000_000:
                raise HTTPException(
                    status_code=413,
                    detail="画像の縦横サイズが大きすぎます",
                )
            image.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail="画像ファイルを読み取れません"
        ) from exc

    try:
        result = await run_in_threadpool(
            multimodal_service.analyze_picture,
            image_bytes,
            media_type,
            child_name.strip() or "きみ",
            child_age=child_age,
            child_avoid=child_avoid,
        )
    except MultimodalAIError as exc:
        raise _friendly(502, FRIENDLY_AI_ERROR, exc) from exc

    # おしゃべり画面は質問の文字を先に見せ、声はあとで頼む（with_audio=false）
    result["audio_url"] = (
        await _synthesize(
            result.get("question_speech") or result["question"], "character", "question", voice
        )
        if with_audio
        else None
    )
    result["analysis_id"] = await run_in_threadpool(
        product_data_service.save_analysis,
        guardian_id=guardian["id"],
        consent_id=consent_id,
        image_bytes=image_bytes,
        media_type=media_type,
        result=result,
    )
    return result


@app.post("/api/v1/transcribe")
async def transcribe_child_audio(
    file: UploadFile = File(...),
    guardian: dict = Depends(current_guardian),
):
    del guardian
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=422, detail="録音データが空です")
    if len(audio_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="録音は15MB以下にしてください")
    try:
        text = await run_in_threadpool(
            multimodal_service.transcribe,
            audio_bytes,
            file.filename or "reply.webm",
            file.content_type or "audio/webm",
        )
    except MultimodalAIError as exc:
        raise _friendly(503, FRIENDLY_LISTEN_ERROR, exc) from exc
    return {"text": text, "ai_mode": "gemini"}


async def _create_story(
    request: StoryRequest, guardian: dict[str, str]
) -> StoryResponse:
    try:
        await run_in_threadpool(
            product_data_service.require_active_consent,
            request.consent_id,
            guardian["id"],
        )
    except ConsentNotFoundError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    if not request.image_description.strip() or not request.child_reply.strip():
        raise HTTPException(status_code=422, detail="絵の説明と子どもの返答が必要です")
    # 画面の時間は見ない。話している途中で時間がきても、その1冊は最後まで作る
    usage = await run_in_threadpool(account_service.get_usage, guardian["id"])
    night = request.experience_mode == "bedtime"  # 寝る前は、昼とは別に1冊（D-21）
    if usage["night_books_remaining" if night else "books_remaining"] <= 0:
        raise HTTPException(
            status_code=429, detail="今日の絵本冊数に達しました。続きはまた明日にしましょう"
        )
    try:
        story = await run_in_threadpool(
            multimodal_service.generate_story,
            request.image_description,
            request.child_reply,
            request.child_name,
            request.experience_mode,
            child_age=request.child_age,
            child_likes=request.child_likes,
            child_avoid=request.child_avoid,
            today_note=request.today_note,
            conversation=[t.model_dump() for t in request.conversation],
            focus_labels=request.focus_labels,
        )
    except MultimodalAIError as exc:
        raise _friendly(502, FRIENDLY_AI_ERROR, exc) from exc

    # 声はぜんぶ同時に作る（7つでも約8秒。順番だと40秒以上かかる）
    choices = story.get("choices") or []
    choice_line = (
        story.get("choices_speech")
        or choices_line(choices)
        if request.experience_mode == "day" and len(choices) >= 2
        else ""
    )
    # 声には、漢字まじりの「声用の文」を渡す（ひらがなだけだと読み違える）
    jobs = [
        _synthesize(
            story.get("character_line_speech") or story["character_line"],
            "character", "character", request.voice,
        ),
        *(
            _synthesize(scene.get("speech") or scene["text"], "narrator", "scene")
            for scene in story["scenes"]
        ),
    ]
    if choice_line:
        jobs.append(_synthesize(choice_line, "narrator", "choices"))
    # 題名を読むのは昼の紙芝居だけ（寝る前は流さないので作らない）
    if request.experience_mode == "day":
        jobs.append(
            _synthesize(story.get("title_speech") or story["title"], "narrator", "title")
        )
    voices = await asyncio.gather(*jobs)
    scene_count = len(story["scenes"])
    character_url = voices[0]
    scene_urls = voices[1 : 1 + scene_count]
    choices_url = voices[1 + scene_count] if choice_line else None
    title_url = voices[-1] if request.experience_mode == "day" else None
    # 保存用・寝る前モード用に、場面の声を1本につなぐ（結末をつなぐときにも使う）
    narrator_url = (
        await _combine_story_audio(*scene_urls) if len(scene_urls) > 1 else scene_urls[0]
    )
    full_audio_url = await _combine_story_audio(narrator_url, character_url)
    try:
        book_id = await run_in_threadpool(
            product_data_service.save_story,
            guardian_id=guardian["id"],
            consent_id=request.consent_id,
            analysis_id=request.analysis_id,
            child_display_name="きみ",  # 呼び名は端末にだけ置く約束なので、記録しない（D-2）
            experience_mode=request.experience_mode,
            child_reply=request.child_reply,
            story=story,
            audio_url_narrator=narrator_url,
            audio_url_character=character_url,
            audio_url_full=full_audio_url,
            ai_provider="Google Gemini",
            ai_model=multimodal_service.model,
            tts_config={
                "engine": tts_service.engine_name,
                "roles": tts_service.role_voices,
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await run_in_threadpool(
        lambda: account_service.increment_book(guardian["id"], night=night)
    )
    return StoryResponse(
        book_id=book_id,
        title=story["title"],
        scenes=[
            SceneOut(text=scene["text"], focus=scene["focus"], audio_url=url)
            for scene, url in zip(story["scenes"], scene_urls)
        ],
        audio_url_title=title_url,
        audio_url_choices=choices_url,
        story_text=story["narration"],
        character_line=story["character_line"],
        child_reply=request.child_reply,
        audio_url_narrator=narrator_url,
        audio_url_character=character_url,
        audio_url_full=full_audio_url,
        next_action_prompt=story["next_question"],
        ai_mode=story["ai_mode"],
        experience_mode=request.experience_mode,
        choices=story["choices"],
    )


@app.post("/api/v1/chat/turn", response_model=ChatTurnResponse)
async def chat_turn(
    request: ChatTurnRequest,
    guardian: dict = Depends(current_guardian),
):
    """子どもの答えを受け止めて、次の質問を声つきで返す（最大3往復）。"""
    try:
        await run_in_threadpool(
            product_data_service.require_active_consent,
            request.consent_id,
            guardian["id"],
        )
    except ConsentNotFoundError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    try:
        turn = await run_in_threadpool(
            lambda: multimodal_service.chat_turn(
                image_description=request.image_description,
                history=[t.model_dump() for t in request.history],
                child_name=request.child_name,
                child_age=request.child_age,
                child_likes=request.child_likes,
                child_avoid=request.child_avoid,
                max_turns=MAX_CHAT_TURNS,
            )
        )
    except MultimodalAIError as exc:
        raise _friendly(502, FRIENDLY_AI_ERROR, exc) from exc
    # 文字だけを先に返す（約1秒）。声は画面から /api/v1/tts/synthesize で別に頼む。
    # 声づくりは約5秒かかるので、待つあいだに返事の文字を見せられる。
    return ChatTurnResponse(
        speech=turn.get("speech")
        or " ".join(x for x in (turn["reaction"], turn["next_question"]) if x),
        reaction=turn["reaction"],
        next_question=turn["next_question"],
        done=turn["done"],
        ai_mode=turn["ai_mode"],
    )


@app.post("/api/v1/story", response_model=StoryResponse)
async def create_story(
    request: StoryRequest,
    guardian: dict = Depends(current_guardian),
):
    return await _create_story(request, guardian)


# 結末の文章は紙芝居を見ているあいだに2つとも作っておき、声は選ばれた方だけ作る（D-12）。
# 1台で動かしているので、サーバーのメモリに置く。
ENDING_CACHE_SECONDS = 30 * 60
_ending_tasks: dict[tuple[str, str], tuple[float, asyncio.Task]] = {}


async def _write_ending(
    book: dict, choice: str, child_name: str, child_age, child_avoid, today_note: str = ""
) -> dict:
    """結末の文章だけを作る（声は、子どもが選んだ方だけ _voice_ending で作る）。"""
    return await run_in_threadpool(
        lambda: multimodal_service.continue_story(
            title=book["title"],
            story_text=book["story_text"],
            selected_choice=choice,
            child_name=child_name,
            child_age=child_age,
            child_avoid=child_avoid,
            today_note=today_note,
        )
    )


# 結末の語りを流しているあいだに作る、セリフの声（作品の番号 → 作っている途中の処理）
_ending_voice_tasks: dict[str, asyncio.Task] = {}


def _discard_voice(task: asyncio.Task) -> None:
    """使わなくなった声を消す（作り途中なら、できあがってから消す）。"""

    def cleanup(done: asyncio.Task) -> None:
        if not done.cancelled() and done.exception() is None:
            (AUDIO_DIR / Path(done.result()).name).unlink(missing_ok=True)

    task.add_done_callback(cleanup)


async def _finish_ending_voice(
    book: dict, consent_id: str, narrator_url: str, character_task: asyncio.Task
) -> str | None:
    """セリフの声を待って、1本につないで保存する。画面が閉じられても最後までやる。"""
    character_url = await character_task
    try:
        full_url = await _combine_story_audio(
            book["audio_url_narrator"], book["audio_url_character"], narrator_url, character_url
        )
    except HTTPException:  # つなげなくてもセリフは使える。作品が消されていたら、下で声も消える
        full_url = None
    saved = await run_in_threadpool(
        lambda: product_data_service.save_ending_voices(
            consent_id=consent_id, book_id=book["id"],
            audio_url_character=character_url, audio_url_full=full_url,
        )
    )
    return character_url if saved else None


def _purge_old_endings() -> None:
    limit = time.monotonic() - ENDING_CACHE_SECONDS
    for key in [k for k, (at, _) in _ending_tasks.items() if at < limit]:
        _ending_tasks.pop(key)


async def _load_day_book(consent_id: str, book_id: str, guardian: dict) -> dict:
    try:
        book = await run_in_threadpool(
            product_data_service.get_book, consent_id, book_id, guardian["id"]
        )
    except (ConsentNotFoundError, BookNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if book["experience_mode"] != "day":
        raise HTTPException(status_code=422, detail="寝る前モードでは選択ゲームを行いません")
    return book


class PrepareEndingsRequest(BaseModel):
    consent_id: str
    book_id: str
    child_name: str = "きみ"
    child_age: int | None = Field(default=None, ge=2, le=9)
    child_avoid: str = Field(default="", max_length=60)
    today_note: str = Field(default="", max_length=60)  # 最後のひとことに使うだけ。残さない


@app.post("/api/v1/story/prepare-endings", status_code=202)
async def prepare_endings(
    request: PrepareEndingsRequest,
    guardian: dict = Depends(current_guardian),
):
    """紙芝居が始まったら呼ぶ。2つの結末の文章を裏で作り始め、すぐ返す（声はまだ作らない）。"""
    book = await _load_day_book(request.consent_id, request.book_id, guardian)
    if book.get("ending_text"):  # もう選んで結末ができている
        return {"preparing": 0}
    _purge_old_endings()
    started = 0
    for choice in book["choices"][:2]:
        key = (request.book_id, choice)
        if key in _ending_tasks:
            continue
        task = asyncio.create_task(
            _write_ending(
                book, choice, request.child_name, request.child_age, request.child_avoid,
                request.today_note,
            )
        )
        task.add_done_callback(lambda t: t.cancelled() or t.exception())  # 失敗は選んだときに作り直す
        _ending_tasks[key] = (time.monotonic(), task)
        started += 1
    return {"preparing": started}


# ===== おはなしの たな（昔話・世界の名作） =====
# 本文・絵・語りの声は static/tales/ に用意済み。AI を使うのは、子どもの予想を受け止めるときと、
# 子どもが考えた続きを作るときだけ。
def _load_tales() -> dict[str, dict]:
    path = STATIC_DIR / "tales" / "tales.json"
    try:
        return {t["id"]: t for t in json.loads(path.read_text(encoding="utf-8"))["tales"]}
    except (OSError, ValueError, KeyError):
        logger.warning("おはなしの たなを読めませんでした", exc_info=True)
        return {}


TALES = _load_tales()


def _tale(tale_id: str) -> dict:
    tale = TALES.get(tale_id)
    if tale is None:
        raise HTTPException(status_code=404, detail="おはなしが見つかりません")
    return tale


async def _require_consent_and_usage(consent_id: str, guardian: dict) -> None:
    try:
        await run_in_threadpool(
            product_data_service.require_active_consent, consent_id, guardian["id"]
        )
        await run_in_threadpool(account_service.assert_usage_allowed, guardian["id"])
    except ConsentNotFoundError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except UsageLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc


class TaleReactRequest(BaseModel):
    consent_id: str
    tale_id: str
    scene_index: int = Field(ge=0, le=20)
    answer: str = Field(default="", max_length=200)
    child_name: str = "きみ"
    child_age: int | None = Field(default=None, ge=2, le=9)
    child_avoid: str = Field(default="", max_length=60)


@app.post("/api/v1/tales/react")
async def tale_react(request: TaleReactRequest, guardian: dict = Depends(current_guardian)):
    """昔話の途中の「どうなると おもう？」に答えたとき、予想を受け止める（声は画面から頼む）。"""
    tale = _tale(request.tale_id)
    scenes = tale["scenes"]
    if request.scene_index >= len(scenes) or "ask" not in scenes[request.scene_index]:
        raise HTTPException(status_code=422, detail="この場面には問いかけがありません")
    await _require_consent_and_usage(request.consent_id, guardian)
    try:
        return await run_in_threadpool(
            lambda: multimodal_service.tale_react(
                tale_title=tale["title"],
                story_so_far="".join(s["speech"] for s in scenes[: request.scene_index + 1]),
                question=scenes[request.scene_index]["ask"]["question"],
                answer=request.answer,
                child_name=request.child_name,
                child_age=request.child_age,
                child_avoid=request.child_avoid,
            )
        )
    except MultimodalAIError as exc:
        raise _friendly(502, FRIENDLY_AI_ERROR, exc) from exc


class TalePrediction(BaseModel):
    question: str = Field(default="", max_length=120)
    answer: str = Field(default="", max_length=200)


class TaleEndingRequest(BaseModel):
    consent_id: str
    tale_id: str
    answer: str = Field(default="", max_length=200)
    predictions: list[TalePrediction] = Field(default_factory=list, max_length=4)
    child_name: str = "きみ"
    child_age: int | None = Field(default=None, ge=2, le=9)
    child_avoid: str = Field(default="", max_length=60)


@app.post("/api/v1/tales/ending")
async def tale_ending(request: TaleEndingRequest, guardian: dict = Depends(current_guardian)):
    """山場から先を、子どもが考えたとおりのお話にする（1冊として数える）。"""
    tale = _tale(request.tale_id)
    await _require_consent_and_usage(request.consent_id, guardian)
    try:
        ending = await run_in_threadpool(
            lambda: multimodal_service.tale_ending(
                tale_title=tale["title"],
                setup=tale["finale"]["setup"],
                question=tale["finale"]["question"],
                answer=request.answer,
                predictions=[p.model_dump() for p in request.predictions],
                child_name=request.child_name,
                child_age=request.child_age,
                child_avoid=request.child_avoid,
            )
        )
    except MultimodalAIError as exc:
        raise _friendly(502, FRIENDLY_AI_ERROR, exc) from exc
    urls = await asyncio.gather(
        *(_synthesize(scene["speech"], "narrator", "tale") for scene in ending["scenes"])
    )
    await run_in_threadpool(account_service.increment_book, guardian["id"])
    return {
        "scenes": [
            {"text": scene["text"], "audio_url": url}
            for scene, url in zip(ending["scenes"], urls)
        ],
        "next_prompt": ending["next_prompt"],
        "ai_mode": ending["ai_mode"],
    }


@app.post(
    "/api/v1/story/continue",
    response_model=StoryContinuationResponse,
)
async def continue_story(
    request: StoryContinuationRequest,
    guardian: dict = Depends(current_guardian),
):
    try:
        book = await run_in_threadpool(
            product_data_service.get_book,
            request.consent_id,
            request.book_id,
            guardian["id"],
        )
    except (ConsentNotFoundError, BookNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if book["experience_mode"] != "day":
        raise HTTPException(
            status_code=422,
            detail="寝る前モードでは選択ゲームを行いません",
        )
    if request.selected_choice not in book["choices"]:
        raise HTTPException(status_code=422, detail="この作品にない選択肢です")
    if book.get("ending_text"):
        raise HTTPException(status_code=409, detail="この作品の選択はすでに確定しています")
    ending = None
    cached = _ending_tasks.pop((request.book_id, request.selected_choice), None)
    for choice in book["choices"]:
        _ending_tasks.pop((request.book_id, choice), None)  # 選ばれなかった方は使わない
    if cached:
        try:
            ending = await cached[1]
        except Exception:  # noqa: BLE001 - 先に作るのに失敗したら、ここで作り直す
            logger.warning("先に作った結末が使えなかったので作り直します", exc_info=True)
    if ending is None:
        try:
            ending = await _write_ending(
                book, request.selected_choice,
                request.child_name, request.child_age, request.child_avoid,
                request.today_note,
            )
        except MultimodalAIError as exc:
            raise _friendly(502, FRIENDLY_AI_ERROR, exc) from exc
    # 2つの声を同時に作り始め、語りができたらすぐ返す。セリフは語りのあいだに仕上げる
    character_task = asyncio.create_task(_synthesize(
        ending.get("character_line_speech") or ending["character_line"],
        "character", "ending_character", request.voice,
    ))
    try:
        narrator_url = await _synthesize(
            ending.get("narration_speech") or ending["narration"], "narrator", "ending_narrator"
        )
    except HTTPException:
        _discard_voice(character_task)
        raise
    try:
        await run_in_threadpool(
            product_data_service.save_ending,
            guardian_id=guardian["id"],
            consent_id=request.consent_id,
            book_id=request.book_id,
            selected_choice=request.selected_choice,
            ending=ending,
            audio_url_narrator=narrator_url,
        )
    except (ValueError, ConsentNotFoundError, BookNotFoundError) as exc:
        _discard_voice(character_task)
        (AUDIO_DIR / Path(narrator_url).name).unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    finishing = asyncio.create_task(
        _finish_ending_voice(book, request.consent_id, narrator_url, character_task)
    )
    _ending_voice_tasks[request.book_id] = finishing

    def finished(task: asyncio.Task) -> None:
        _ending_voice_tasks.pop(request.book_id, None)
        if not task.cancelled() and task.exception() is not None:
            logger.warning("結末のセリフの声を作れませんでした", exc_info=task.exception())

    finishing.add_done_callback(finished)
    return StoryContinuationResponse(
        selected_choice=request.selected_choice,
        ending_text=ending["narration"],
        character_line=ending["character_line"],
        next_action_prompt=ending["next_question"],
        audio_url_narrator=narrator_url,
        ai_mode=ending["ai_mode"],
    )


class EndingVoiceRequest(BaseModel):
    consent_id: str
    book_id: str


@app.post("/api/v1/story/ending-voice")
async def ending_voice(
    request: EndingVoiceRequest,
    guardian: dict = Depends(current_guardian),
):
    """結末のセリフの声を受け取る（まだなら、できるまで待つ）。作れなかったら null。"""
    await _load_day_book(request.consent_id, request.book_id, guardian)
    task = _ending_voice_tasks.get(request.book_id)
    if task:
        try:
            return {"audio_url_character": await asyncio.shield(task)}
        except Exception:  # noqa: BLE001 - 記録は finished で残す。画面は文字だけで進む
            return {"audio_url_character": None}
    book = await _load_day_book(request.consent_id, request.book_id, guardian)
    return {"audio_url_character": book.get("ending_audio_url_character")}


@app.post("/api/v1/generate-story", response_model=StoryResponse)
async def generate_story_compat(
    context: str = Form(...),
    child_text: str = Form(...),
    child_name: str = Form("きみ"),
    experience_mode: Literal["day", "bedtime"] = Form("day"),
    consent_id: str = Form(...),
    analysis_id: str = Form(...),
    guardian: dict = Depends(current_guardian),
):
    """Compatibility endpoint for consent-aware multipart clients."""
    return await _create_story(
        StoryRequest(
            consent_id=consent_id,
            analysis_id=analysis_id,
            image_description=context,
            child_reply=child_text,
            child_name=child_name,
            experience_mode=experience_mode,
        ),
        guardian,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


@app.api_route(f"{AUDIO_URL_PREFIX}/{{name}}", methods=["GET", "HEAD"], include_in_schema=False)
async def read_audio(name: str, guardian: dict = Depends(current_guardian)):
    """作った声は、その家庭がログインしているときだけ聞ける（子どもの言葉が入るため、D-22）。"""
    path = AUDIO_DIR / name
    owned = await run_in_threadpool(product_data_service.owns_audio, guardian["id"], name)
    if not owned or not path.is_file():
        raise HTTPException(status_code=404, detail="声が見つかりません")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})


# 上の声の入口より先に登録すると、/static/audio がそのまま開けてしまうので、最後に置く
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
