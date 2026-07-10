# 音声クローン＆TTS 環境ガイド（ElevenLabs API）

市場化（商用化）に向けた高品質かつ安定した音声クローンを実現するため、オープンソースのローカルモデル（GPT-SoVITS等）ではなく、業界標準のクラウドAPIである **ElevenLabs** を採用します。

## ElevenLabs を採用する理由
1. **圧倒的な品質と自然さ**: 日本語にも対応した `Eleven Multilingual v2` モデル等は、非常に自然な感情表現が可能です。
2. **Instant Voice Cloning**: 数十秒〜1分程度のクリアな音声データをアップロードするだけで、即座に自分の声のクローン（カスタムボイス）を作成できます。ローカルでの煩雑なモデル学習（GPU不要）が一切不要です。
3. **商用利用とスケーラビリティ**: 開発環境のセットアップがAPIキーの発行のみで済み、プロダクトがスケールした際もサーバー管理の負担がありません。

## 1. ElevenLabs のセットアップ手順

1. **アカウント作成**
   [ElevenLabs 公式サイト](https://elevenlabs.io/) にアクセスし、アカウントを作成します。（ボイスクローン機能を利用する場合は、Starterプラン等の有料サブスクリプションが必要です）
2. **APIキーの取得**
   ログイン後、右上のプロフィールアイコンから「Profile」を開き、APIキー（API Key）をコピーします。
3. **環境変数への設定**
   プロジェクトのルートディレクトリに `.env` ファイルを作成し、以下のようにAPIキーを保存します。
   ```
   ELEVENLABS_API_KEY=your_api_key_here
   ```

## 2. 自分の声のクローン作成（Instant Voice Cloning）

1. ElevenLabsのダッシュボード左側メニューから **Voices** -> **Add a new voice** を選択します。
2. **Instant Voice Cloning** を選びます。
3. 録音した自分の声（ノイズのない静かな環境で録音した1分程度の音声ファイル）をアップロードします。
4. 声の名前（例: "Mom's Voice"）をつけて保存します。
5. 作成された声のID（Voice ID）を取得し、アプリの設定ファイルや `.env` に保存して利用します。

## 3. テストの実行

プログラムからElevenLabsのAPIを叩いて音声を生成するには、Pythonのライブラリ（`elevenlabs`等）を使用します。

```bash
pip install elevenlabs python-dotenv
```
（実装例は `app/services/tts_service.py` を参照してください）
