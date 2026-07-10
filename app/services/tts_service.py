import requests
import os

class GPTSoVITSService:
    """
    ローカルで起動したGPT-SoVITSのAPIサーバーと通信し、
    テキストからクローン音声を生成するサービスクラス
    """
    def __init__(self, api_url="http://127.0.0.1:9880"):
        self.api_url = api_url

    def generate_audio(self, text: str, output_path: str, character_emotion: str = "default"):
        """
        テキストを音声に変換し、指定したパスに保存する
        """
        # GPT-SoVITS APIのエンドポイント (v2 APIを想定)
        # 実際の設定に合わせて text_language や prompt_text を変更します
        params = {
            "text": text,
            "text_language": "ja",
        }
        
        try:
            print(f"[{character_emotion}] 音声を生成中...: {text}")
            response = requests.get(self.api_url, params=params)
            response.raise_for_status()
            
            # 音声ファイルを保存
            with open(output_path, "wb") as f:
                f.write(response.content)
            print(f"音声生成完了: {output_path}")
            return output_path
            
        except requests.exceptions.RequestException as e:
            print(f"音声生成エラー: GPT-SoVITS APIに接続できません。サーバーが起動しているか確認してください。({e})")
            return None
