import os
from app.services.tts_service import GPTSoVITSService

def main():
    # 録音データを保存するディレクトリを作成
    os.makedirs("outputs", exist_ok=True)
    
    # サービスの初期化（デフォルトはローカルポート 9880）
    tts = GPTSoVITSService()
    
    print("=== 音声クローン（TTS）テスト ===")
    
    # テスト用のテキスト
    test_texts = [
        ("narrator", "これは、あなたが描いた絵から始まる、世界に一つだけの物語です。"),
        ("character", "わあ！僕に魔法をかけてくれてありがとう！一緒に冒険に出発しよう！")
    ]
    
    for role, text in test_texts:
        output_file = f"outputs/test_{role}.wav"
        result = tts.generate_audio(text=text, output_path=output_file, character_emotion=role)
        
        if result:
            print(f"-> 保存成功: {result}")
            # Windowsの場合、自動で音声を再生する
            os.system(f'start "" "{result}"')
        else:
            print("-> 失敗: GPT-SoVITSのAPIサーバーが立ち上がっていない可能性があります。")
            break

if __name__ == "__main__":
    main()
