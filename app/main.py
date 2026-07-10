from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel

app = FastAPI(title="Picture Story Generator API", version="0.1.0")

class StoryResponse(BaseModel):
    story_text: str
    audio_url_narrator: str | None = None
    audio_url_character: str | None = None
    next_action_prompt: str | None = None

@app.get("/")
def read_root():
    return {"message": "Welcome to the Picture Story Generator API"}

@app.post("/api/v1/analyze-picture")
async def analyze_picture(file: UploadFile = File(...)):
    """
    画像をアップロードしてVision APIで解析し、子どもへの最初の「問いかけ」を生成するエンドポイント
    """
    # TODO: OpenAI Vision API (GPT-4o) 連携処理を実装
    # 疑似レスポンス
    return {
        "status": "success",
        "question": "これは赤い車かな？ どこにお出かけするの？",
        "audio_url": "/static/audio/question_001.wav"
    }

@app.post("/api/v1/generate-story", response_model=StoryResponse)
async def generate_story(child_audio: UploadFile = File(...), context: str = Form(...)):
    """
    子どもの音声（返答）を受け取り、STTでテキスト化し、物語の続きを生成するエンドポイント
    """
    # TODO: Whisper APIで音声をテキスト化
    # TODO: LLMで物語生成
    # TODO: GPT-SoVITS等でナレーターとキャラクターの音声を生成
    return StoryResponse(
        story_text="「ブーブー！」赤い車は、大きなお山に向かって走り出しました。",
        audio_url_narrator="/static/audio/narrator_001.wav",
        audio_url_character="/static/audio/character_001.wav",
        next_action_prompt="お山に着いたら、何をして遊ぶのかな？"
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
