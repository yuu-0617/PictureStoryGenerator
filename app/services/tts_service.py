import os
import requests
from dotenv import load_dotenv

load_dotenv()

class ElevenLabsService:
    """
    ElevenLabs APIを使用して高品質な音声合成を行うサービスクラス
    """
    def __init__(self):
        self.api_key = os.getenv("ELEVENLABS_API_KEY")
        self.base_url = "https://api.elevenlabs.io/v1/text-to-speech"
        
        # 例: デフォルトのVoice IDを設定 (実際のIDに置き換えてください)
        self.voices = {
            "narrator": "EXAVITQu4vr4xnSDxMaL", # 例: 落ち着いた大人の声 or 保護者のクローン音声
            "character": "pNInz6obbfDQGcgMyIGb", # 例: 元気な子どもの声
            "default": "EXAVITQu4vr4xnSDxMaL"
        }

    def generate_audio(self, text: str, output_path: str, role: str = "default"):
        """
        ElevenLabs APIを呼び出して音声を生成し、ファイルに保存する
        """
        if not self.api_key:
            print("エラー: ELEVENLABS_API_KEY が設定されていません。")
            return None

        voice_id = self.voices.get(role, self.voices["default"])
        url = f"{self.base_url}/{voice_id}"
        
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": self.api_key
        }
        
        data = {
            "text": text,
            "model_id": "eleven_multilingual_v2", # 日本語対応モデル
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75
            }
        }
        
        try:
            print(f"[{role}] ElevenLabs APIで音声を生成中...: {text}")
            response = requests.post(url, json=data, headers=headers)
            response.raise_for_status()
            
            with open(output_path, "wb") as f:
                f.write(response.content)
                
            print(f"音声生成完了: {output_path}")
            return output_path
            
        except requests.exceptions.RequestException as e:
            print(f"ElevenLabs API接続エラー: {e}")
            return None
