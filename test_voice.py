import os
from app.services.tts_service import VoicevoxService

def main():
    os.makedirs("outputs", exist_ok=True)
    
    tts = VoicevoxService()
    
    print("=== VOICEVOX 音声テスト ===")
    print("※ 事前にVOICEVOXアプリを起動しておいてください\n")
    
    test_texts = [
        ("narrator", "これは、あなたが描いた絵から始まる、世界に一つだけの物語です。"),
        ("character", "わあ！僕に魔法をかけてくれてありがとう！一緒に冒険に出発しよう！")
    ]
    
    for role, text in test_texts:
        output_file = f"outputs/test_{role}.wav"
        result = tts.generate_audio(text=text, output_path=output_file, role=role)
        
        if result:
            print(f"-> 保存成功: {result}")
            os.system(f'start "" "{result}"')
        else:
            print("-> 音声の生成に失敗しました。")
            break

if __name__ == "__main__":
    main()
