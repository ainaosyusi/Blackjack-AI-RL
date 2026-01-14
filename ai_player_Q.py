import copy
import socket
import argparse
import numpy as np
from classes import Action, Strategy, QTable, Player, get_card_info, get_action_name
from config import PORT, BET, INITIAL_MONEY, N_DECKS


# --------------------
# カード情報 / Hi-Lo カウント
# --------------------
HI_LO_MAP = {
    2: +1,
    3: +1,
    4: +1,
    5: +1,
    6: +1,
    7: 0,
    8: 0,
    9: 0,
    10: -1,
    11: -1,  # J
    12: -1,  # Q
    13: -1,  # K
    1: -1,   # A
}

TC_MIN = -4
TC_MAX = 4


# 1ゲームあたりのRETRY回数の上限
RETRY_MAX = 10


ACTIONS = [
    Action.STAND,
    Action.HIT,
    Action.DOUBLE_DOWN,
    Action.SURRENDER,
    Action.RETRY,
]

# ε-greedy設定
EPSILON_START = 0.20
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.9995


### グローバル変数 ###

# ゲームごとのRETRY回数のカウンター
g_retry_counter = 0

# Hi-Lo カウント関連
g_running_count = 0
g_cards_counted = 0

# 直近に取得したプレイヤーカード（ランク番号）
g_last_player_card_rank = 0

# アクション可否
g_can_double = True
g_can_surrender = True

# 直前行動がRETRYだったかどうか
g_prev_was_retry = False

# プレイヤークラスのインスタンスを作成
player = Player(initial_money=INITIAL_MONEY, basic_bet=BET)

# ディーラーとの通信用ソケット
soc = None

# Q学習用のQテーブル
q_table = QTable(action_class=Action, default_value=0)

# ε-greedyパラメータ
g_epsilon = EPSILON_START

# Q学習の設定値
LEARNING_RATE = 0.2 # 学習率
DISCOUNT_FACTOR = 0.99 # 割引率


# 総カード枚数
TOTAL_CARDS = 52 * N_DECKS


### 関数 ###

# カードID(0-51)からランク番号(1-13)を取得
def get_rank(card_info: int) -> int:
    return (card_info % 13) + 1


# カードの点数（Aは11として扱い，後で調整）
def card_points(card_info: int) -> int:
    rank = get_rank(card_info)
    if rank == 1:
        return 11
    return min(rank, 10)


# Hi-Lo値を取得
def hi_lo_value(card_info: int) -> int:
    return HI_LO_MAP[get_rank(card_info)]


# ランニングカウントを更新
def update_running_count(cards):
    global g_running_count, g_cards_counted
    if not cards:
        return
    counted = 0
    for card in cards:
        if card is None:
            continue
        g_running_count += hi_lo_value(card)
        counted += 1
    g_cards_counted += counted


# デッキ残枚数からTrue Countを計算
def get_true_count() -> int:
    remaining_cards = max(1, TOTAL_CARDS - g_cards_counted)
    decks_remaining = remaining_cards / 52.0
    true_count = int(g_running_count / decks_remaining)
    return max(TC_MIN, min(TC_MAX, true_count))


def tc_bucket_from_counts(running_count: int, remaining_cards: int) -> int:
    decks_left = max(1.0, remaining_cards / 52.0)
    tc = int(running_count / decks_left)
    return max(TC_MIN, min(TC_MAX, tc))


def is_high_rank(rank: int) -> int:
    return 1 if rank in (9, 10, 11, 12, 13) else 0


def dealer_strong_flag(up_val: int) -> int:
    return 1 if up_val in (9, 10, 11) else 0


# プレイヤー手札の合計値とソフト判定
def evaluate_player_hand(hand) -> tuple:
    cards = getattr(hand, 'cards', [])
    total = 0
    aces_as_eleven = 0
    for card in cards:
        rank = get_rank(card)
        if rank == 1:
            total += 11
            aces_as_eleven += 1
        else:
            total += min(rank, 10)
    while total > 21 and aces_as_eleven > 0:
        total -= 10
        aces_as_eleven -= 1
    soft = aces_as_eleven > 0
    return total, soft


# ディーラーのアップカード（2-11/A=11）を取得
def dealer_up_value(card_info: int) -> int:
    rank = get_rank(card_info)
    if rank == 1:
        return 11
    return 10 if rank >= 10 else rank


# 基本戦略（Hi-Loインデックス調整前）
def basic_strategy_action(total: int, soft: bool, dealer_up: int, can_double: bool, can_surrender: bool) -> Action:
    if soft:
        if total <= 17:
            return Action.HIT
        if total == 18:
            if dealer_up in (2, 7, 8):
                return Action.STAND
            if 3 <= dealer_up <= 6 and can_double:
                return Action.DOUBLE_DOWN
            return Action.HIT if dealer_up in (9, 10, 11) else Action.STAND
        return Action.STAND

    if total <= 8:
        return Action.HIT
    if total == 9:
        if 3 <= dealer_up <= 6 and can_double:
            return Action.DOUBLE_DOWN
        return Action.HIT
    if total == 10:
        if 2 <= dealer_up <= 9 and can_double:
            return Action.DOUBLE_DOWN
        return Action.HIT
    if total == 11:
        if dealer_up != 11 and can_double:
            return Action.DOUBLE_DOWN
        return Action.HIT
    if total == 12:
        if 4 <= dealer_up <= 6:
            return Action.STAND
        return Action.HIT
    if 13 <= total <= 16:
        if can_surrender and total == 16 and dealer_up == 10:
            return Action.SURRENDER
        if 2 <= dealer_up <= 6:
            return Action.STAND
        return Action.HIT
    return Action.STAND


# Hi-Loインデックスによる逸脱を適用
def apply_index_override(action: Action, total: int, soft: bool, dealer_up: int, true_count: int, can_double: bool) -> Action:
    if not soft and total == 16 and dealer_up == 10 and true_count >= 0:
        return Action.STAND
    if not soft and total == 15 and dealer_up == 10 and true_count >= 4:
        return Action.STAND
    if not soft and total == 10 and dealer_up == 10 and true_count >= 4 and can_double:
        return Action.DOUBLE_DOWN
    if not soft and total == 11 and dealer_up == 11 and true_count >= 1 and can_double:
        return Action.DOUBLE_DOWN
    if not soft and total == 10 and dealer_up == 11 and true_count >= 4 and can_double:
        return Action.DOUBLE_DOWN
    if not soft and total == 9 and dealer_up == 2 and true_count >= 1 and can_double:
        return Action.DOUBLE_DOWN
    if not soft and total == 9 and dealer_up == 7 and true_count >= 3 and can_double:
        return Action.DOUBLE_DOWN
    if not soft and total == 12 and dealer_up == 3 and true_count >= 2:
        return Action.STAND
    if not soft and total == 12 and dealer_up == 2 and true_count >= 3:
        return Action.STAND
    if not soft and total == 12 and dealer_up == 4 and true_count < 0:
        return Action.HIT
    if soft and total == 19 and dealer_up == 6 and true_count >= 1 and can_double:
        return Action.DOUBLE_DOWN
    return action


def double_allowed(state) -> bool:
    pt = state[0]
    soft_flag = state[1]
    dealer_up = state[2]
    can_double = bool(state[3]) if len(state) > 3 else True
    if not can_double:
        return False
    if soft_flag:
        return 3 <= dealer_up <= 6 and 13 <= pt <= 18
    if pt == 9:
        return 3 <= dealer_up <= 6
    if pt == 10:
        return 2 <= dealer_up <= 9
    if pt == 11:
        return 2 <= dealer_up <= 10
    return False


def retry_allowed(state, prev_was_retry: bool) -> bool:
    """
    RETRY を許可するかどうかを判定する関数（条件ゆるめ版）
    state: get_state() が返すタプル
      0: 合計 pt
      1: soft_flag (0/1)
      2: dealer_up (2〜11)
      5: retries_left
      6: tc (True Count バケット)
    """
    pt = state[0]
    soft_flag = state[1]
    dealer_up = state[2]
    retries_left = state[5] if len(state) > 5 else 0
    tc = state[6] if len(state) > 6 else 0

    # 物理的に不可能 or 連続 RETRY は禁止
    if retries_left <= 0 or prev_was_retry:
        return False

    # ソフトハンドは対象外（とりあえず今はハードだけ）
    if soft_flag:
        return False

    # ★条件をかなりゆるめたポイント★
    #   - pt <= 12（弱いハンド）
    #   - ディーラー 8, 9, 10, A（強め）
    #   - True Count <= 0（シュー的にもあまり美味しくない）
    if pt <= 12 and dealer_up in (8, 9, 10, 11) and tc <= 0:
        return True

    return False



def mask_actions(state, prev_was_retry: bool):
    mask = {a: True for a in ACTIONS}
    pt = state[0]
    can_double = bool(state[3]) if len(state) > 3 else True
    can_surrender = bool(state[4]) if len(state) > 4 else True
    if pt <= 11:
        mask[Action.STAND] = False
    if pt >= 19:
        mask[Action.HIT] = False
        mask[Action.RETRY] = False
    if not double_allowed(state):
        mask[Action.DOUBLE_DOWN] = False
    if not can_surrender:
        mask[Action.SURRENDER] = False
    if not retry_allowed(state, prev_was_retry):
        mask[Action.RETRY] = False
    return mask


def allow_surrender(state) -> bool:
    pt = state[0]
    soft_flag = state[1]
    dealer_up = state[2]
    can_surrender = bool(state[4]) if len(state) > 4 else True
    tc = state[6] if len(state) > 6 else 0
    if not can_surrender:
        return False
    if soft_flag or pt >= 17:
        return False
    if tc > -1:
        return False
    if pt == 16 and dealer_up in (9, 10, 11):
        if dealer_up == 10 and tc >= 0:
            return False
        return True
    if pt == 15 and dealer_up == 10 and tc <= 1:
        return True
    return False


def postprocess_action(action: Action, state, candidates):
    if action == Action.SURRENDER and not allow_surrender(state):
        for fallback in (Action.HIT, Action.STAND):
            if fallback in candidates:
                return fallback
        return candidates[0]
    return action


def _up_to_val(up):
    return up


def _is_soft_total(pt, soft_flag):
    return bool(soft_flag)


def _prefer_action(name: str, candidates):
    mapping = {
        "HIT": Action.HIT,
        "STAND": Action.STAND,
        "DOUBLE": Action.DOUBLE_DOWN,
        "SURRENDER": Action.SURRENDER,
        "RETRY": Action.RETRY,
    }
    act = mapping.get(name)
    if act is None:
        return None
    return act if act in candidates else None


def basic_guard(action: Action, state, candidates):
 # ★ RETRY なら基本ストラテジーで上書きしない
    if action == Action.RETRY:
        return action
    
    pt = state[0]
    soft_flag = state[1]
    up = state[2]
    can_double = bool(state[3]) if len(state) > 3 else True
    can_surrender = bool(state[4]) if len(state) > 4 else True
    tc = state[6] if len(state) > 6 else 0

    upv = _up_to_val(up)
    is_soft = _is_soft_total(pt, soft_flag)

    chosen = action

    def pick(name: str):
        return _prefer_action(name, candidates)

    # Absolute guards
    if not is_soft and pt >= 17:
        forced = pick("STAND")
        if forced:
            return forced
    if pt == 21:
        forced = pick("STAND")
        if forced:
            return forced
    if is_soft and pt == 12:
        forced = pick("HIT")
        if forced:
            return forced

    # Double control
    if can_double and Action.DOUBLE_DOWN in candidates:
        if not is_soft:
            if pt == 11:
                forced = pick("DOUBLE")
                if forced:
                    return forced
            if pt == 10 and 2 <= upv <= 9:
                forced = pick("DOUBLE")
                if forced:
                    return forced
            if pt == 9 and 3 <= upv <= 6:
                forced = pick("DOUBLE")
                if forced:
                    return forced
        else:
            if 13 <= pt <= 18 and 3 <= upv <= 6:
                forced = pick("DOUBLE")
                if forced:
                    return forced

    # Surrender control (only when count is poor)
    if can_surrender and tc <= -1:
        if (pt == 16 and upv in (9, 10, 11)) or (pt == 15 and upv == 10):
            forced = pick("SURRENDER")
            if forced:
                return forced

    # Hard totals basic logic
    if not is_soft:
        if pt <= 8:
            forced = pick("HIT")
            if forced:
                return forced
        if pt == 9:
            if can_double and 3 <= upv <= 6:
                forced = pick("DOUBLE")
                if forced:
                    return forced
            forced = pick("HIT")
            if forced:
                return forced
        if pt == 10:
            if can_double and 2 <= upv <= 9:
                forced = pick("DOUBLE")
                if forced:
                    return forced
            forced = pick("HIT")
            if forced:
                return forced
        if pt == 11:
            if can_double:
                forced = pick("DOUBLE")
                if forced:
                    return forced
            forced = pick("HIT")
            if forced:
                return forced
        if pt == 12:
            if 4 <= upv <= 6:
                forced = pick("STAND")
                if forced:
                    return forced
            forced = pick("HIT")
            if forced:
                return forced
        if 13 <= pt <= 16:
            if 2 <= upv <= 6:
                forced = pick("STAND")
                if forced:
                    return forced
            forced = pick("HIT")
            if forced:
                return forced
        return chosen

    # Soft totals
    if pt <= 17:
        forced = pick("HIT")
        if forced:
            return forced
    if pt == 18:
        if can_double and 3 <= upv <= 6:
            forced = pick("DOUBLE")
            if forced:
                return forced
        if upv in (2, 7, 8):
            forced = pick("STAND")
            if forced:
                return forced
        if upv in (9, 10, 11):
            forced = pick("HIT")
            if forced:
                return forced
        forced = pick("STAND")
        if forced:
            return forced
        return chosen

    forced = pick("STAND")
    if forced:
        return forced
    return chosen


def retry_policy(action: Action, state, candidates):
    """
    Q が RETRY を選んだときに、最終チェックを行う。
    条件を満たさなければ HIT / STAND にフォールバック。
    """
    global g_prev_was_retry

    # そもそも RETRY 以外なら何もしない
    if action != Action.RETRY:
        return action

    # retry_allowed() の判定に通るなら RETRY をそのまま許可
    if retry_allowed(state, g_prev_was_retry):
        return action

    # 条件を満たさない RETRY は、HIT → STAND の優先順で差し替え
    if Action.HIT in candidates:
        return Action.HIT
    if Action.STAND in candidates:
        return Action.STAND
    return candidates[0] if candidates else action


def masked_available_actions(state, available=None):
    global g_prev_was_retry
    available_actions = list(available) if available is not None else get_available_actions()
    if not available_actions:
        return []
    mask = mask_actions(state, g_prev_was_retry)
    filtered = [a for a in available_actions if mask.get(a, True)]
    return filtered if filtered else available_actions


# 現在選択可能な行動の一覧を取得
def get_available_actions():
    actions = [Action.HIT, Action.STAND]
    if g_can_double and player.get_num_player_cards() == 2 and player.get_money() >= player.get_current_bet():
        actions.append(Action.DOUBLE_DOWN)
    if g_can_surrender:
        actions.append(Action.SURRENDER)
    if (
        g_retry_counter < RETRY_MAX
        and player.get_num_player_cards() > 0
        and player.get_money() >= player.current_bet // 4
    ):
        actions.append(Action.RETRY)
    return actions


# 基本戦略に基づく推奨行動（利用可能な行動に限定）
def recommended_action(available=None) -> Action:
    p_hand, d_hand = get_current_hands()
    total, soft = evaluate_player_hand(p_hand)
    dealer_card = dealer_up_value(d_hand[0]) if len(d_hand.cards) > 0 else 2
    can_double = g_can_double and player.get_num_player_cards() == 2 and player.get_money() >= player.get_current_bet()
    can_surrender = g_can_surrender
    base_action = basic_strategy_action(total, soft, dealer_card, can_double, can_surrender)
    true_count = get_true_count()
    action = apply_index_override(base_action, total, soft, dealer_card, true_count, can_double)
    available_actions = list(available) if available is not None else get_available_actions()
    if not available_actions:
        return Action.STAND
    if action == Action.DOUBLE_DOWN and not can_double:
        action = Action.HIT
    if action == Action.SURRENDER and not can_surrender:
        action = Action.HIT
    if action not in available_actions:
        if Action.HIT in available_actions:
            return Action.HIT
        return available_actions[0]
    return action


# Q値に基づく最良行動（同値の際は基本戦略を優先）
def select_greedy_action(state, available):
    if not available:
        return Action.STAND
    q_values = np.array([q_table.get_Q_value(state, a) for a in available])
    max_value = np.max(q_values)
    best_actions = [a for a, v in zip(available, q_values) if v == max_value]
    if len(best_actions) > 1:
        rec = recommended_action(available)
        if rec in best_actions:
            return rec
    return np.random.choice(best_actions)


# ゲームを開始する
def game_start(game_ID=0):
    global g_retry_counter, player, soc, g_running_count, g_cards_counted, g_can_double, g_can_surrender, g_last_player_card_rank, g_prev_was_retry

    print('Game {0} start.'.format(game_ID))
    print('  money: ', player.get_money(), '$')

    # RETRY回数カウンターの初期化
    g_retry_counter = 0
    g_can_double = True
    g_can_surrender = True
    g_last_player_card_rank = 0
    g_prev_was_retry = False

    # ディーラープログラムに接続する
    soc = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    soc.connect((socket.gethostname(), PORT))
    soc.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    # ベット
    bet, money = player.set_bet()
    print('Action: BET')
    print('  money: ', money, '$')
    print('  bet: ', bet, '$')

    # ディーラーから「カードシャッフルを行ったか否か」の情報を取得
    # シャッフルが行われた場合は True が, 行われなかった場合は False が，変数 cardset_shuffled にセットされる
    # なお，本サンプルコードではここで取得した情報は使用していない
    cardset_shuffled = player.receive_card_shuffle_status(soc)
    if cardset_shuffled:
        print('Dealer said: Card set has been shuffled before this game.')
        g_running_count = 0
        g_cards_counted = 0
        g_last_player_card_rank = 0

    # ディーラーから初期カード情報を受信
    dc, pc1, pc2 = player.receive_init_cards(soc)
    update_running_count([dc, pc1, pc2])
    g_last_player_card_rank = get_rank(pc2)
    print('Delaer gave cards.')
    print('  dealer-card: ', get_card_info(dc))
    print('  player-card 1: ', get_card_info(pc1))
    print('  player-card 2: ', get_card_info(pc2))
    print('  current score: ', player.get_score())

# 現時点での手札情報（ディーラー手札は見えているもののみ）を取得
def get_current_hands():
    return copy.deepcopy(player.player_hand), copy.deepcopy(player.dealer_hand)

# HITを実行する
def hit():
    global player, soc, g_can_double, g_can_surrender, g_last_player_card_rank

    print('Action: HIT')

    g_can_double = False
    g_can_surrender = False

    # ディーラーにメッセージを送信
    player.send_message(soc, 'hit')

    # ディーラーから情報を受信
    pc, score, status, rate, dc = player.receive_message(dsoc=soc, get_player_card=True, get_dealer_cards=True)
    update_running_count([pc])
    g_last_player_card_rank = get_rank(pc)
    print('  player-card {0}: '.format(player.get_num_player_cards()), get_card_info(pc))
    print('  current score: ', score)

    # バーストした場合はゲーム終了
    if status == 'bust':
        update_running_count(dc)
        for i in range(len(dc)):
            print('  dealer-card {0}: '.format(i+2), get_card_info(dc[i]))
        print("  dealer's score: ", player.get_dealer_score())
        soc.close() # ディーラーとの通信をカット
        reward = player.update_money(rate=rate) # 所持金額を更新
        print('Game finished.')
        print('  result: bust')
        print('  money: ', player.get_money(), '$')
        return reward, True, status

    # バーストしなかった場合は続行
    else:
        return 0, False, status

# STANDを実行する
def stand():
    global player, soc

    print('Action: STAND')

    # ディーラーにメッセージを送信
    player.send_message(soc, 'stand')

    # ディーラーから情報を受信
    score, status, rate, dc = player.receive_message(dsoc=soc, get_dealer_cards=True)
    update_running_count(dc)
    print('  current score: ', score)
    for i in range(len(dc)):
        print('  dealer-card {0}: '.format(i+2), get_card_info(dc[i]))
    print("  dealer's score: ", player.get_dealer_score())

    # ゲーム終了，ディーラーとの通信をカット
    soc.close()

    # 所持金額を更新
    reward = player.update_money(rate=rate)
    print('Game finished.')
    print('  result: ', status)
    print('  money: ', player.get_money(), '$')
    return reward, True, status

# DOUBLE_DOWNを実行する
def double_down():
    global player, soc, g_can_double, g_can_surrender, g_last_player_card_rank

    print('Action: DOUBLE DOWN')

    g_can_double = False
    g_can_surrender = False

    # 今回のみベットを倍にする
    bet, money = player.double_bet()
    print('  money: ', money, '$')
    print('  bet: ', bet, '$')

    # ディーラーにメッセージを送信
    player.send_message(soc, 'double_down')

    # ディーラーから情報を受信
    pc, score, status, rate, dc = player.receive_message(dsoc=soc, get_player_card=True, get_dealer_cards=True)
    update_running_count([pc])
    g_last_player_card_rank = get_rank(pc)
    update_running_count(dc)
    print('  player-card {0}: '.format(player.get_num_player_cards()), get_card_info(pc))
    print('  current score: ', score)
    for i in range(len(dc)):
        print('  dealer-card {0}: '.format(i+2), get_card_info(dc[i]))
    print("  dealer's score: ", player.get_dealer_score())

    # ゲーム終了，ディーラーとの通信をカット
    soc.close()

    # 所持金額を更新
    reward = player.update_money(rate=rate)
    print('Game finished.')
    print('  result: ', status)
    print('  money: ', player.get_money(), '$')
    return reward, True, status

# SURRENDERを実行する
def surrender():
    global player, soc

    print('Action: SURRENDER')

    # ディーラーにメッセージを送信
    player.send_message(soc, 'surrender')

    # ディーラーから情報を受信
    score, status, rate, dc = player.receive_message(dsoc=soc, get_dealer_cards=True)
    update_running_count(dc)
    print('  current score: ', score)
    for i in range(len(dc)):
        print('  dealer-card {0}: '.format(i+2), get_card_info(dc[i]))
    print("  dealer's score: ", player.get_dealer_score())

    # ゲーム終了，ディーラーとの通信をカット
    soc.close()

    # 所持金額を更新
    reward = player.update_money(rate=rate)
    print('Game finished.')
    print('  result: ', status)
    print('  money: ', player.get_money(), '$')
    return reward, True, status

# RETRYを実行する
def retry():
    global player, soc, g_last_player_card_rank

    print('Action: RETRY')

    # ベット額の 1/4 を消費
    penalty = player.current_bet // 4
    player.consume_money(penalty)
    print('  player-card {0} has been removed.'.format(player.get_num_player_cards()))
    print('  money: ', player.get_money(), '$')

    # ディーラーにメッセージを送信
    player.send_message(soc, 'retry')

    # ディーラーから情報を受信
    pc, score, status, rate, dc = player.receive_message(dsoc=soc, get_player_card=True, get_dealer_cards=True, retry_mode=True)
    update_running_count([pc])
    g_last_player_card_rank = get_rank(pc)
    print('  player-card {0}: '.format(player.get_num_player_cards()), get_card_info(pc))
    print('  current score: ', score)

    # バーストした場合はゲーム終了
    if status == 'bust':
        update_running_count(dc)
        for i in range(len(dc)):
            print('  dealer-card {0}: '.format(i+2), get_card_info(dc[i]))
        print("  dealer's score: ", player.get_dealer_score())
        soc.close() # ディーラーとの通信をカット
        reward = player.update_money(rate=rate) # 所持金額を更新
        print('Game finished.')
        print('  result: bust')
        print('  money: ', player.get_money(), '$')
        return reward-penalty, True, status

    # バーストしなかった場合は続行
    else:
        return -penalty, False, status

# 行動の実行
def act(action: Action):
    if action == Action.HIT:
        return hit()
    elif action == Action.STAND:
        return stand()
    elif action == Action.DOUBLE_DOWN:
        return double_down()
    elif action == Action.SURRENDER:
        return surrender()
    elif action == Action.RETRY:
        return retry()
    else:
        exit()


### これ以降の関数が重要 ###

# 現在の状態の取得
def get_state():
    p_hand, d_hand = get_current_hands()
    total, soft = evaluate_player_hand(p_hand)
    dealer_card = dealer_up_value(d_hand[0]) if len(d_hand.cards) > 0 else 2
    can_double = 1 if g_can_double and player.get_num_player_cards() == 2 and player.get_money() >= player.get_current_bet() else 0
    can_surrender = 1 if g_can_surrender else 0
    retries_left = max(0, RETRY_MAX - g_retry_counter)
    remaining_cards = max(1, TOTAL_CARDS - g_cards_counted)
    tc = tc_bucket_from_counts(g_running_count, remaining_cards)
    clipped_total = max(4, min(total, 31))
    last_high = is_high_rank(g_last_player_card_rank)
    dealer_flag = dealer_strong_flag(dealer_card)
    return (
        clipped_total,
        1 if soft else 0,
        dealer_card,
        can_double,
        can_surrender,
        retries_left,
        tc,
        last_high,
        dealer_flag,
    )

# 行動戦略
def select_action(state, strategy: Strategy):
    global g_prev_was_retry
    actual_available = get_available_actions()
    if len(actual_available) == 0:
        g_prev_was_retry = False
        return Action.STAND

    candidates = masked_available_actions(state, actual_available)
    if not candidates:
        candidates = actual_available

    if strategy == Strategy.QMAX:
        action = select_greedy_action(state, candidates)
    elif strategy == Strategy.E_GREEDY:
        if np.random.rand() < g_epsilon:
            action = np.random.choice(candidates)
        else:
            action = select_greedy_action(state, candidates)
    elif strategy == Strategy.RANDOM:
        action = np.random.choice(candidates)
    else:
        action = recommended_action(candidates)

    action = basic_guard(action, state, candidates)
    action = retry_policy(action, state, candidates)
    action = postprocess_action(action, state, candidates)
    if action not in actual_available:
        if Action.HIT in actual_available:
            action = Action.HIT
        else:
            action = actual_available[0]
    g_prev_was_retry = action == Action.RETRY
    return action


### ここから処理開始 ###

def main():
    global g_retry_counter, player, soc, q_table, g_epsilon, g_prev_was_retry

    parser = argparse.ArgumentParser(description='AI Black Jack Player (Q-learning)')
    parser.add_argument('--games', type=int, default=1, help='num. of games to play')
    parser.add_argument('--history', type=str, default='play_log.csv', help='filename where game history will be saved')
    parser.add_argument('--load', type=str, default='', help='filename of Q table to be loaded before learning')
    parser.add_argument('--save', type=str, default='', help='filename where Q table will be saved after learning')
    parser.add_argument('--testmode', help='this option runs the program without learning', action='store_true')
    args = parser.parse_args()

    n_games = args.games + 1

    # Qテーブルをロード
    if args.load != '':
        q_table.load(args.load)

    # ログファイルを開く
    logfile = open(args.history, 'w')
    print('state,action,result,reward', file=logfile) # ログファイルにヘッダ行（項目名の行）を出力

    # n_games回ゲームを実行
    for n in range(1, n_games):

        # nゲーム目を開始
        game_start(n)

        # 「現在の状態」を取得
        state = get_state()

        while True:

            # 次に実行する行動を選択
            if args.testmode:
                action = select_action(state, Strategy.QMAX)
            else:
                action = select_action(state, Strategy.E_GREEDY)
            action_name = get_action_name(action) # 行動名を表す文字列を取得

            # 選択した行動を実際に実行
            # 戻り値:
            #   - done: 終了フラグ．今回の行動によりゲームが終了したか否か（終了した場合はTrue, 続行中ならFalse）
            #   - reward: 獲得金額（ゲーム続行中の場合は 0 , ただし RETRY を実行した場合は1回につき -BET/4 ）
            #   - status: 行動実行後のプレイヤーステータス（バーストしたか否か，勝ちか負けか，などの状態を表す文字列）
            reward, done, status = act(action)

            # 実行した行動がRETRYだった場合はRETRY回数カウンターを1増やす
            if action == Action.RETRY:
                g_retry_counter += 1

            # 「現在の状態」を再取得
            prev_state = state # 行動前の状態を別変数に退避
            state = get_state()

            # Qテーブルを更新
            if not args.testmode:
                current_q = q_table.get_Q_value(prev_state, action)
                if done:
                    target = reward
                else:
                    next_actions = masked_available_actions(state)
                    if not next_actions:
                        next_actions = get_available_actions()
                    if len(next_actions) == 0:
                        next_best = 0.0
                    else:
                        next_best = max(q_table.get_Q_value(state, a) for a in next_actions)
                    target = reward + DISCOUNT_FACTOR * next_best
                updated_q = (1 - LEARNING_RATE) * current_q + LEARNING_RATE * target
                q_table.set_Q_value(prev_state, action, updated_q)

            # ログファイルに「行動前の状態」「行動の種類」「行動結果」「獲得金額」などの情報を記録
            print('"{}",{},{},{}'.format(prev_state, action_name, status, reward), file=logfile)

            # 終了フラグが立った場合はnゲーム目を終了
            if done == True:
                break

        if not args.testmode:
            g_epsilon = max(EPSILON_MIN, g_epsilon * EPSILON_DECAY)

        print('')

    # ログファイルを閉じる
    logfile.close()

    # Qテーブルをセーブ
    if args.save != '':
        q_table.save(args.save)


if __name__ == '__main__':
    main()
