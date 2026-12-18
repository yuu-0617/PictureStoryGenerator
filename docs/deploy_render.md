# Render への公開手順

このアプリは FastAPI、SQLite、生成音声ファイルを使用するため、初回ベータ版は
Vercel ではなく Render の Docker Web Service と Persistent Disk で公開します。

## 事前に用意するもの

- GitHub の非公開リポジトリ
- Render アカウント
- Google AI Studio で発行した `GEMINI_API_KEY`

API キーや `.env` は GitHub に追加しないでください。Render の Environment にだけ
登録します。

## 1. GitHub へ送る

プロジェクトのルートで、送信先を設定して push します。

```powershell
git add .
git commit -m "Prepare private beta deployment"
git branch -M main
git remote add origin https://github.com/<account>/<repository>.git
git push -u origin main
```

既に `origin` がある場合は `git remote add` を実行しません。

## 2. Render Blueprint を作る

1. Render Dashboard で **New > Blueprint** を選ぶ
2. GitHub の対象リポジトリを接続する
3. リポジトリ直下の `render.yaml` を読み込ませる
4. `GEMINI_API_KEY` に実際のAPIキーを入力する
5. **Apply** を押してデプロイする

`render.yaml` により、Docker Web Service、Singaporeリージョン、ヘルスチェック、
1 GBのPersistent Disk、Gemini TTSがまとめて設定されます。Persistent Diskを使う
ため、無料プランではなく有料のStarter Web Serviceを使用します。

## 3. 公開確認

デプロイ完了後、Renderが表示したURLで次を確認します。

```text
https://<service-name>.onrender.com/api/v1/health
https://<service-name>.onrender.com/static/demo.html
```

ヘルスチェックで次が返ればサーバー側は準備完了です。

- `status`: `ready`
- `multimodal_ai.mode`: `gemini`
- `tts.engine`: `Gemini TTS`
- `beta.invite_required`: `true`

## 4. 招待コードを発行する

Render Shellから次を実行します。

```bash
python scripts/create_beta_invite.py --label family-01 --max-uses 1 --expires-days 14
```

サーバーと同じ `APP_DATA_DIR`（`/var/data`）のデータベースに自動で書き込みます。

発行されたコードは対象の保護者だけに送ります。SNSや公開ページには掲載しません。

## 重要な運用上の注意

- `/var/data` はPersistent Diskです。SQLite、画像、生成音声はここへ保存されます。
- Renderのサービスを削除するとディスクも失う可能性があるため、定期バックアップが必要です。
- `GEMINI_API_KEY` をログ、画面、GitHubへ出さないでください。
- ベータ公開前に、利用規約・プライバシー表示・削除操作を実機で確認してください。
- 現在のSQLite構成は限定ベータ向けです。本格販売前にPostgreSQLとオブジェクト
  ストレージへ移行します。
