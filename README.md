# Lightning AutoEncoder

PyTorch Lightningのチュートリアル（[Lightning in 15 minutes](https://lightning.ai/docs/pytorch/stable/home/introduction)）をベースに、`src` レイアウトによるパッケージ管理・型ヒント・pytestによるテストコードを導入したプロジェクトです。

## ディレクトリ構成

```text
.
├── pyproject.toml                   # パッケージ・依存関係設定
├── uv.lock                          # ロックファイル
├── main.py                          # オートエンコーダの学習・推論スクリプト
├── src/
│   └── lightning_autoencoder/
│       ├── __init__.py
│       └── model.py                 # 型ヒント付きLitAutoEncoder定義
└── tests/
    └── test_model.py                # 入出力次元を検証するpytestコード