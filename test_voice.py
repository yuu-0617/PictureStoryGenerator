import os
from app.services.tts_service import ElevenLabsService

def main():
    os.makedirs("outputs", exist_ok=True)
    
    tts = ElevenLabsService()
    
    print("=== ElevenLabs API 音声テスト ===")
    
    if not tts.api_key:
        print("【注意】ルートディレクトリに .env ファイルを作成し、ELEVENLABS_API_KEY を設定してください。")
        return
        
    test_texts = [
        ("narrator", "これは、あなたが描いた絵から始まる、世界に一つだけの物語です。"),
        ("character", "わあ！僕に魔法をかけてくれてありがとう！一緒に冒険に出発しよう！")
    ]
    
    for role, text in test_texts:
        output_file = f"outputs/test_{role}.mp3"
        result = tts.generate_audio(text=text, output_path=output_file, role=role)
        
        if result:
            print(f"-> 保存成功: {result}")
            os.system(f'start "" "{result}"')
        else:
            print("-> 音声の生成に失敗しました。")
            break

if __name__ == "__main__":
    main()
