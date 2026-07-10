import requests
import json
import urllib.parse

class VoicevoxService:
    """
    ローカルで起動したVOICEVOXのAPIを使用して、
    完全に自然な日本語イントネーションの音声を生成するサービスクラス
    """
    def __init__(self, host="127.0.0.1", port=50021):
        self.base_url = f"http://{host}:{port}"
        
        # スピーカーID（例: 3=ずんだもん ノーマル, 2=四国めたん ノーマル）
        # アプリ上で確認できます
        self.speakers = {
            "narrator": 2,  # 落ち着いた声の例
            "character": 3, # 元気な子どもの声の例
            "default": 3
        }

    def generate_audio(self, text: str, output_path: str, role: str = "default"):
        """
        VOICEVOX APIを叩いて音声を生成し、保存する
        """
        speaker_id = self.speakers.get(role, self.speakers["default"])
        
        try:
            print(f"[{role}] VOICEVOXで音声合成クエリを作成中...: {text}")
            
            # 1. 音声合成用のクエリを作成
            query_url = f"{self.base_url}/audio_query?text={urllib.parse.quote(text)}&speaker={speaker_id}"
            query_res = requests.post(query_url)
            query_res.raise_for_status()
            query_json = query_res.json()
            
            # 2. クエリをもとに音声を合成
            print(f"[{role}] 音声データを生成中...")
            synth_url = f"{self.base_url}/synthesis?speaker={speaker_id}"
            synth_res = requests.post(synth_url, json=query_json)
            synth_res.raise_for_status()
            
            # ファイルに保存
            with open(output_path, "wb") as f:
                f.write(synth_res.content)
                
            print(f"音声生成完了: {output_path}")
            return output_path
            
        except requests.exceptions.RequestException as e:
            print(f"VOICEVOX API接続エラー: VOICEVOXアプリが起動しているか確認してください。({e})")
            return None
