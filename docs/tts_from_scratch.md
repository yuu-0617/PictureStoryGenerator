# 日本語TTSをランダム初期値から自作する実装ガイド

## 0. このガイドでいう「自作」

このリポジトリの既存TTSは、`app/services/tts_service.py` からVOICEVOXのHTTP APIを呼ぶ方式です。これは製品MVPとして妥当ですが、TTSモデル自体を学習しているわけではありません。

今回追加した `tts_from_scratch/` は、次の意味での自作TTSです。

- 日本語テキストを音素列へ変換する。
- 音素列からメルスペクトログラムを予測するニューラルネットワークを実装する。
- ネットワークの重みをランダム初期値から自分の音声データで学習する。
- 予測したメルスペクトログラムから波形を復元してWAVへ保存する。

PyTorchの自動微分と、日本語形態素・読み解析用のOpen JTalkは利用しますが、学習済みTTSモデルやVOICEVOXの合成結果は学習・推論に利用しません。Open JTalkはこの実装では `g2p()`、つまり文字から音素への変換だけに使います。

これは「既存の大規模モデルを数分の音声で微調整するボイスクローン」とは別です。ランダム初期値から一人の声を学ばせる場合、20本の録音は動作確認用にしかならず、実用的な明瞭さを目指すなら同一話者・同一録音条件の数時間、品質を追うなら8〜10時間程度を出発点にしてください。

## 1. `docs/` 全体との対応

既存3文書のTTS要件を、この実装では次のように扱います。

| 文書の要件 | 今回の対応 |
|---|---|
| AIからの問いかけ | 任意の日本語をWAVへ合成できる |
| 地の文とセリフの役割分離 | 初版は役割ごとに1チェックポイントを割り当てる |
| 保護者の声 | 同意を得て録音した成人話者データだけで別モデルを学習する |
| おやすみモード | 映像と独立したWAVなので音声のみ再生できる |
| アーカイブと再生成 | テキスト、チェックポイント版、設定、乱数条件を保存する |
| MVPのVOICEVOX | 削除せず、製品品質のフォールバック/A-B比較対象として残す |

既存文書はVOICEVOX、CoeFont、Azure、GPT-SoVITSを候補にしていますが、いずれも今回の「ランダム初期値から学習するコード」そのものではありません。自作モデルは研究・検証用の交換可能なバックエンドとして追加し、本番移行は評価結果で判断します。

## 2. 全体構成

```text
日本語テキスト
  │  NFKC正規化・空白整理
  ▼
Open JTalk G2P
  │  例: こんにちは → k o N n i ch i w a
  ▼
音素ID列
  ▼
Encoder: Embedding → 1-D Conv×3 → BiLSTM
  ▼
Location-sensitive Attention
  ▼
自己回帰Decoder + Stop Gate
  │
  ├─ 予測メル ─────────┐
  └─ Postnet補正メル ───┤
                         ▼
              逆Mel変換 + Griffin–Lim
                         ▼
                    24 kHz PCM16 WAV
```

Tacotron系を選んだ理由は、音素ごとの時間長ラベルや強制アラインメントを最初から用意しなくても、attentionがテキストと音声の対応を学習できるためです。代わりに、長文で読み飛ばし・反復が起きやすいという弱点があります。推論時は文単位に分けて合成してください。

初版のGriffin–Limは波形位相を反復推定するため、音声は金属的になります。ここまででデータ、音素化、attention、発音を検証し、製品品質へ進む段階でHiFi-GAN等の学習型ボコーダへ置き換えます。

## 3. 環境構築

### 3.1 推奨環境

- 64-bit Python 3.10
- Windows 10/11 またはLinux
- NVIDIA GPUを強く推奨
- このPCではRTX 3050 Laptop 6GBを想定し、`batch_size=4`、勾配蓄積4回を初期値にしている
- 学習データ保存用に20GB以上の空きを推奨

このワークスペースで現在選ばれているグローバルPython 3.13環境は、PyTorch/OpenMPの競合を起こしているため流用しません。独立した環境を作ります。

### 3.2 Windows + Conda

PowerShellでリポジトリ直下へ移動し、次を実行します。

```powershell
conda create -n picture-tts python=3.10 -y
conda activate picture-tts
python -m pip install --upgrade pip setuptools wheel
```

PyTorchはCPU版とCUDA版で配布元が異なるため、`requirements-tts.txt`には含めていません。必ず[PyTorch公式インストール選択画面](https://pytorch.org/get-started/locally/)で、OS・pip・Python・GPUに合うコマンドを確認してください。

このPCのNVIDIA GPUで使う例は次のとおりです。

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-tts.txt
```

`pyopenjtalk 0.4.1` はsource distributionなので、WindowsでwheelをビルドするためにVisual Studio 2022 Build Toolsの「C++によるデスクトップ開発」とMSVCが必要です。`Microsoft Visual C++ 14.x is required` やCMake関連のエラーが出た場合はBuild Toolsを追加し、新しいPowerShellで同じ `pip install` を再実行してください。`requirements-tts.txt` にはPython側のCMake/Cythonも含めています。

CPUだけで構文、前処理、少数データのスモークテストをする場合は次です。本学習は現実的な速度になりません。

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-tts.txt
```

確認します。

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -c "import pyopenjtalk; print(pyopenjtalk.g2p('こんにちは'))"
```

`torch.cuda.is_available()` が `False` の場合は、学習を始める前にPyTorchのインストール先とNVIDIAドライバを確認してください。システムへ別途インストールしたCUDA Toolkitの表示値と、PyTorch wheel名の `cu128` は同じである必要はありません。公式選択画面の対応wheelを使います。

### 3.3 macOS/Linux

Python 3.10の仮想環境を作り、PyTorch公式選択画面のコマンドを実行した後、共通依存を入れます。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
# ここでPyTorch公式が示すOS別コマンドを実行
python -m pip install -r requirements-tts.txt
```

## 4. 録音データを作る

### 4.1 必要な条件

最初は必ず単一話者で学習します。

- 成人話者本人から、用途、保存期間、削除方法を示した明示的同意を得る。
- 子どもの録音を、対話用に収集したという理由だけでTTS学習へ転用しない。
- 同じマイク、口との距離、部屋、入力ゲインを全セッションで保つ。
- BGM、ノイズ除去で崩れた声、強い残響、クリッピングを避ける。
- 1ファイルに1発話、目安2〜10秒、前後無音は0.1〜0.3秒程度にする。
- 24,000 Hz、mono、16-bit PCM WAVへ統一する。
- 読み間違い、咳、言い直しを含むテイクは除外する。

`examples/tts/recording_prompts_ja.txt` は形式確認用の20文です。これだけで自然なTTSにはなりません。実データでは、物語文だけに偏らず、清濁音、拗音、促音、長音、数字、日付、時刻、助数詞、疑問、感嘆、固有名を含む数千文を用意します。

### 4.2 ディレクトリ

```text
data/tts/raw/
├── metadata.psv
└── wavs/
    ├── 000001.wav
    ├── 000002.wav
    └── ...
```

PowerShellで雛形を作る例です。

```powershell
New-Item -ItemType Directory -Force data/tts/raw/wavs
Copy-Item examples/tts/metadata.example.psv data/tts/raw/metadata.psv
```

WAV変換にFFmpegを使う場合の例です。入力を上書きせず、変換後を試聴してください。

```powershell
ffmpeg -i input.wav -ac 1 -ar 24000 -sample_fmt s16 data/tts/raw/wavs/000001.wav
```

### 4.3 `metadata.psv` の書き方

UTF-8、区切り文字 `|`、1行目にヘッダを書きます。

```text
id|wav|text|speaker|style
000001|wavs/000001.wav|むかしむかし、赤いくるまがいました。|parent_001|narrator
000002|wavs/000002.wav|きょうは、どんな冒険をしてみたい？|parent_001|narrator
```

- `id`: 重複しない発話ID。
- `wav`: metadataファイルからの相対パス。
- `text`: 実際に発音した内容と一字一句一致させる。読み替えた場合は台本ではなく実際の読みを書く。
- `speaker`: 初版モデルは単一話者なので全行同じ値にする。
- `style`: 将来の拡張用。初版の学習入力には使わない。

波形とテキストがずれるとattentionが学習できません。句読点も間の学習に影響するので、録音時の間と表記方針を統一します。同じ文章の別テイクを残す場合は、学習用と検証用へまたがらないよう片方を除くか、同じsplitへ固定してください。

## 5. 前処理

設定は `configs/tts_baseline.json` です。前処理コマンドは、全WAVを検査し、日本語を音素化し、log-melをキャッシュし、語彙とtrain/validation manifestを作ります。

```powershell
python -m tts_from_scratch.prepare --config configs/tts_baseline.json
```

生成物の想定は次です。

```text
data/tts/processed/
├── vocab.json
├── manifest_train.jsonl
├── manifest_val.jsonl
└── mels/
    ├── 000000_….pt
    └── ...
```

前処理が拒否したWAVは、エラーを無視せず録音または変換を修正します。特に次を確認します。

- PCM16 WAVか。
- sample rate/channelsを正しく読み込めるか。
- 発話時間が0.5〜12秒か。
- `id`が重複していないか。
- 空のtextや存在しないWAVがないか。
- 同一データを異なるsample rate設定で作り直していないか。

設定を変えたら、古い `data/tts/processed` を別名で退避してから再前処理してください。異なるメル設定のキャッシュを混ぜてはいけません。

## 6. コードが行っている計算

### 6.1 テキスト前処理

`tts_from_scratch/frontend.py` は、UnicodeをNFKC正規化し、空白を整理してから `pyopenjtalk.g2p()` を呼びます。前処理時に出現した音素から `vocab.json` を一度だけ作り、学習と推論で同じIDを使います。

推論時に語彙を作り直してはいけません。同じ音素でもIDが変わり、学習済みembeddingと対応しなくなるためです。子どもの名前や作品固有語の読みが誤る場合は、文字列をひらがなへ置き換える読み辞書か、Open JTalkユーザー辞書を追加します。

### 6.2 音声特徴

`tts_from_scratch/audio.py` はPyTorchだけでSTFTとメルフィルタバンクを計算します。波形を \(x[n]\)、窓を \(w[n]\)、hopを \(H\) とすると、短時間フーリエ変換は概ね次です。

\[
X(t,k)=\sum_n x[n]w[n-tH]e^{-j2\pi kn/N}
\]

振幅スペクトルへメルフィルタバンク \(B\) を掛け、対数を取ります。

\[
M=\log\left(\max(B|X|,10^{-5})\right)
\]

モデルが予測するのは位相を持たない \(M\) です。推論ではメルフィルタの疑似逆行列で線形周波数振幅へ戻し、Griffin–Limを反復して位相を推定します。

### 6.3 音響モデル

`tts_from_scratch/model.py` の主な責務は次です。

- `Encoder`: 音素embedding、局所パターンを捉えるConv、前後文脈を読むBiLSTM。
- `LocationSensitiveAttention`: 現在のdecoder状態、encoder出力、直前および累積attentionから次に読む音素を決める。
- `Decoder`: 前フレームを受け取り、`frames_per_step` 枚のメルと終了確率を予測する。
- `Postnet`: 最初のメル予測の残差を畳み込みで補正する。
- `Gate`: 発話終端を学習し、推論ループを止める。

教師あり学習の総損失は次です。

\[
\mathcal L=
\operatorname{L1}(M,\hat M_{before})+
\operatorname{L1}(M,\hat M_{after})+
0.5\,\operatorname{BCE}(g,\hat g)+
0.1\,\mathcal L_{guided-attention}
\]

padding部分はmel損失から除外します。guided-attentionは、音素順と時間順が概ね左上から右下へ進むよう補助する項です。値が有限であることだけでなく、attention画像が対角線状になるかを確認する必要があります。

## 7. 学習

### 7.1 まず少数発話を過学習させる

全データを何日も学習する前に、8〜20発話だけの一時metadataを作り、train/validationの両方に十分なサンプルが残るよう `validation_ratio` を調整します。目的は汎化ではなく、次を確認することです。

- lossが明確に下がる。
- attentionが左上から右下へ伸びる。
- 学習文の音素数に見合う長さでgateが止まる。
- 学習文を合成したとき、少なくともリズムと音の並びが現れる。

これに失敗する状態でデータを増やしても直りません。metadata、メル、mask、gate target、学習率を先に調べます。

### 7.2 本学習コマンド

```powershell
python -m tts_from_scratch.train --config configs/tts_baseline.json
```

中断後に再開する場合は、生成されたチェックポイントを指定します。

```powershell
python -m tts_from_scratch.train `
  --config configs/tts_baseline.json `
  --resume runs/tts_narrator/latest.pt
```

RTX 3050 6GBの初期値は、実バッチ4、勾配蓄積4回で実効バッチ16です。CUDA out of memoryになった場合は、まず `batch_size` を2へ下げ、`gradient_accumulation_steps` を8へ上げます。`num_workers=0` はWindowsでの安全な初期値です。

学習時に見る順番は次です。

1. train/validation lossが有限か。
2. train lossだけ下がってvalidationが悪化していないか。
3. gate lossが下がり、終端位置が合っているか。
4. attentionが単調な対角線になっているか。
5. 固定した未学習文の試聴品質が改善しているか。

最小lossだけを自然さの基準にしません。validationで最良の重みを `best.pt`、再開用を `latest.pt` として使い分けます。

## 8. 推論

```powershell
python -m tts_from_scratch.synthesize `
  --checkpoint runs/tts_narrator/best.pt `
  --text "むかしむかし、赤いくるまがいました。" `
  --output outputs/custom_narrator.wav
```

推論ではチェックポイントに保存した設定と語彙を使います。学習時と異なる `n_mels`、sample rate、frontendで上書きしてはいけません。

自己回帰attentionは長文で破綻しやすいため、API側で `。！？` ごとに分割し、文間へ200〜350 msの無音を入れて結合します。ユーザー入力をそのままファイル名にせず、サーバー側でUUIDを発行し、許可した出力ディレクトリ配下だけへ保存します。

## 9. 既存アプリから呼ぶ

`tts_from_scratch/service.py` は、既存の `VoicevoxService` と同じ形の `generate_audio(text, output_path, role)` を提供します。1つのプロセスで毎回チェックポイントを読み直さず、FastAPIのlifespanなどでサービスを1回だけ初期化します。

概念上の呼び方は次です。

```python
from tts_from_scratch.service import CustomTTSService

tts = CustomTTSService(
    role_checkpoints={
        "narrator": "runs/tts_narrator/best.pt",
        "character": "runs/tts_character/best.pt",
    },
    output_dir="outputs/tts",
)

path = tts.generate_audio(
    text="そろそろご飯の時間だから、絵本を閉じよう。",
    output_path="outputs/tts/transition.wav",
    role="narrator",
)
```

初版は「1話者・1チェックポイント」です。`style`列を付けただけでは感情を制御できません。複数話者・複数感情へ進むときは、十分な各ラベルの音声を集め、speaker/style embeddingをencoder/decoderへ追加します。

本番では次も必要です。

- TTSへ渡す最終テキストに対する安全フィルター。
- 最大文字数、タイムアウト、同時実行数、GPUジョブキュー。
- モデルID、モデルハッシュ、話者、スタイル、速度、sample rateの保存。
- WAV本体はS3等、再生成パラメータとURLはPostgreSQL等へ分離。
- 保護者の同意撤回時に、原音、特徴量、チェックポイント、生成音声を追跡して削除する仕組み。

## 10. 品質評価

「自然な日本語」を受入基準へ分解します。最低限、VOICEVOXと同じ文セットでA/B比較します。

- 発音誤り: 数字、日付、助数詞、固有名、促音、長音を人手確認。
- アクセント誤り: 日本語母語話者がアクセント句と核を確認。
- 明瞭さ: 聞き取った文章と正解文の差を測る。
- 自然さ: 1〜5のMOSを複数評価者で取る。
- 話者類似度: 本人音声と合成音声を同一条件で比較する。
- 頑健性: 長文、未知語、記号、空文字、非常に短い文を試す。
- 性能: Real-Time Factor、VRAM、同時実行時の待ち時間を測る。

ASRへ逆入力した文字誤り率は発音の補助指標にはなりますが、自然さや子ども向けの聞き心地を代用しません。

## 11. 製品品質へ上げる順番

1. metadataと録音品質を固定する。
2. 少数発話を確実に過学習できるようにする。
3. 数時間以上のデータでattentionと発音を安定させる。
4. 固有名の読み辞書を作る。
5. Open JTalkのfull-context labelからアクセント句・アクセント核特徴を追加する。
6. 同じ実音声でHiFi-GAN等のvocoderを学習し、Griffin–Limと交換する。
7. 長文の読み飛ばしが問題なら、強制アラインメント付きFastSpeech系またはVITS系を比較する。
8. 十分なラベル付きデータが集まってからspeaker/style embeddingを追加する。

数分の保護者音声しか収集できない要件を維持するなら、ランダム初期値からの学習ではなく、同意とライセンスを確認した事前学習モデルの微調整、または既存文書にあるCoeFont/Azure/GPT-SoVITSを使うのが現実的です。その場合は「自作TTS」と「ボイスクローン」を製品表示でも混同しないでください。

## 12. データとライセンス

動作研究にはJSUTが使えます。公式説明では、日本語母語話者1名、48 kHz、約10時間の読み上げ音声です。ただし音声の通常条件は学術研究、非商用研究、個人利用であり、商用利用は連絡が必要、再配布は禁止されています。製品用モデルへ無条件に混ぜないでください。必ず配布物の `LICENCE` と[JSUT公式ページ](https://sites.google.com/site/shinnosuketakamichi/publication/jsut)を確認します。

自分で録音した声も、単なるファイルではなく本人性の高い情報です。少なくとも次を記録してください。

- 同意した本人と同意日時。
- 利用目的、モデル学習の有無、第三者共有の有無。
- 保存場所、暗号化、アクセス権、保持期限。
- 同意撤回・削除依頼を受けた時の削除対象。
- 学習済みチェックポイントと生成済み音声まで削除するか。

## 13. 実装ファイル

| ファイル | 内容 |
|---|---|
| `configs/tts_baseline.json` | 24 kHz、小型Tacotronの設定 |
| `requirements-tts.txt` | PyTorch以外のTTS依存 |
| `tts_from_scratch/config.py` | 設定の型、読込、検証 |
| `tts_from_scratch/frontend.py` | 日本語正規化、G2P、語彙 |
| `tts_from_scratch/audio.py` | PCM16 WAV、STFT、mel、Griffin–Lim |
| `tts_from_scratch/dataset.py` | manifest、padding、gate target |
| `tts_from_scratch/prepare.py` | データ検査、split、特徴キャッシュ |
| `tts_from_scratch/model.py` | Encoder、attention、Decoder、Postnet |
| `tts_from_scratch/losses.py` | mask付き損失とguided attention |
| `tts_from_scratch/train.py` | AMP、勾配蓄積、検証、保存、再開 |
| `tts_from_scratch/synthesize.py` | チェックポイント読込とWAV生成 |
| `tts_from_scratch/service.py` | 役割別チェックポイントのアプリ接続 |
| `tests/` | 数値、shape、backward、推論のスモークテスト |

最初の合格点は「WAVが出た」ではなく、「8〜20発話を過学習でき、attentionが対角になり、学習文の音の並びが再現できた」です。その後にデータ量、アクセント特徴、vocoderの順で品質を上げます。
