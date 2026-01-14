# config.py（差し替え案）
# 既存の定数を「環境変数で上書き」できるようにするだけの変更です。

import os

def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    return default if v is None or v == "" else int(v)

# 通信に使用するポート番号（基本的に変更しなくてOK）
# 通信に使用するポート番号
PORT = _env_int("BJ_PORT", 40000)

# デフォルトのベット金額
BET = _env_int("BJ_BET", 20)

# 初期所持金
INITIAL_MONEY = _env_int("BJ_INITIAL_MONEY", 10000)

# 使用するデッキの数
N_DECKS = _env_int("BJ_N_DECKS", 2)

# カードシャッフルの間隔（ゲーム数）
SHUFFLE_INTERVAL = _env_int("BJ_SHUFFLE_INTERVAL", 20)

# カードの残数が何枚を下回った時点で強制的にカードシャッフルを行うか
SHUFFLE_THRESHOLD = _env_int("BJ_SHUFFLE_THRESHOLD", 30)

# 1ゲームで引けるカードの最大枚数
MAX_CARDS_PER_GAME = _env_int("BJ_MAX_CARDS_PER_GAME", 6)
