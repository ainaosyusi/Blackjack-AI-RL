# Blackjack AI Player (Q-Learning)

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-latest-orange.svg)](https://numpy.org/)

本プロジェクトは、強化学習（Q学習）を用いてブラックジャックをプレイするAIエージェントの実装と、その性能評価を行ったものです。ディーラーとプレイヤーがソケット通信を介して対戦する分散システム構成を採用しています。

## 概要

- **分散アーキテクチャ**: ディーラープログラム（サーバー）とプレイヤープログラム（クライアント）がソケット通信（TCP）を介してやり取りします。
- **多様な戦略**:
    - **Q-Learning Player**: Q学習を用いて最適な行動（Hit, Stand, Double Down, Surrender, Retry）を学習します。
    - **Neural Network Player**: 蓄積された対戦ログを基に学習したNNモデルを使用して行動を選択します。
    - **Standard Rules & Custom Rules**: 通常のブラックジャックに加え、独自の「Retry」（再ドロー、ペナルティあり）ルールにも対応。
- **実験ツール**: 異なるデッキ数やシャッフル間隔での収益性を自動で評価するスイートを含みます。

## 技術スタック

- **Language**: Python 3
- **Libraries**: NumPy, Matplotlib, PyTorch (NN用), Pickle
- **Protocol**: Socket (TCP/IP)

## 構成

- `dealer.py`: ゲームの進行管理、カード配布、勝敗判定を行うサーバー。
- `ai_player_Q.py`: Q学習を実装したAIプレイヤー。
- `ai_player_NN.py`: ニューラルネットワークベースのAIプレイヤー。
- `human_player.py`: GUIで人間がプレイするためのクライアント。
- `classes.py` / `config.py`: 共有クラスと各種設定パラメーター。
- `run_all_experiments.py`: 実験自動化スクリプト。

## クイックスタート

### 1. サーバーの起動
まず、ディーラープログラムを起動します。
```bash
python dealer.py
```

### 2. クライアントの起動（例：Q学習プレイヤー）
別のターミナルでプレイヤープログラムを実行します。
```bash
python ai_player_Q.py --games 100 --save QTable.pkl
```

## 注意事項・ライセンス

> [!NOTE]
> 本プロジェクトは大学の講義におけるベースコード（ディーラー通信部等）を基に開発されています。ソースコードの著作権は一部、教材作成者に帰属します。

- **画像の著作権**: `imgs` フォルダのトランプ画像は [ちこデザ](https://chicodeza.com/freeitems/torannpu-illust.html) 様よりお借りした素材です。
- **ライセンス**: 本コードは個人学習・ポートフォリオ用として公開しており、商用利用等は推奨されません。

