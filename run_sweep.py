#!/usr/bin/env python3
"""
run_sweep.py
============

Blackjack dealer/player を「1コマンド」で複数条件・複数セット実行し，
- 生ログ（各セットの最終所持金） runs_YYYYmmdd_HHMMSS.csv
- 集計結果（平均/標準偏差/最小/最大/破産率） summary_YYYYmmdd_HHMMSS.csv

を出力します。

前提:
- dealer.py, ai_player_Q.py, ai_player_rand.py, config.py が同じディレクトリにあること
- config.py が環境変数オーバーライドに対応していること（この回答の patch 参照）
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from statistics import mean, pstdev


MONEY_RE = re.compile(r"^\s*money:\s*([0-9]+)\s*\$", re.IGNORECASE)
# 上の正規表現は「行頭付近に money: 1234 $」の形式のみ拾う（player-card 15 等の誤検出を避ける）


@dataclass(frozen=True)
class Cond:
    player_type: str  # "Q" or "RAND"
    train_games: int  # Qなら games、RANDなら0
    n_decks: int
    shuffle_interval: int
    shuffle_threshold: int


def parse_int_list(s: str) -> list[int]:
    if s.strip() == "":
        return []
    return [int(x) for x in s.split(",")]


def run_one(dealer_cmd: list[str], player_cmd: list[str], env: dict[str, str], timeout_sec: int) -> tuple[int, str]:
    """
    1セット（dealer起動→player実行→dealer停止）を実行し、最終所持金と stdout 全文を返す。
    """
    # dealer 起動
    dealer = subprocess.Popen(
        dealer_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        bufsize=1,
    )

    try:
        # dealer が bind / listen するまで少し待つ（ログを軽く読みつつ）
        t0 = time.time()
        dealer_out = []
        while time.time() - t0 < 3.0:
            if dealer.stdout is None:
                break
            line = dealer.stdout.readline()
            if line:
                dealer_out.append(line)
                # "Waiting for a new player" などが出たら十分
                if "Waiting" in line or "listening" in line or "bind" in line:
                    break
            else:
                time.sleep(0.05)

        # player 実行
        player = subprocess.run(
            player_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            timeout=timeout_sec,
        )

        out = "".join(dealer_out) + (player.stdout or "")

        # 最終所持金を「money: XXX $」の最後の出現から取る
        last_money = None
        for line in out.splitlines():
            m = MONEY_RE.match(line)
            if m:
                last_money = int(m.group(1))

        if last_money is None:
            raise RuntimeError("最終所持金のパースに失敗しました。出力に 'money: <int> $' が見つかりません。")

        return last_money, out

    finally:
        # dealer を止める（環境により SIGINT で綺麗に落ちることが多い）
        for sig in (signal.SIGINT, signal.SIGTERM):
            if dealer.poll() is None:
                try:
                    dealer.send_signal(sig)
                except Exception:
                    pass
                time.sleep(0.2)
        if dealer.poll() is None:
            try:
                dealer.kill()
            except Exception:
                pass


def summarize(values: list[int], bankrupt_cutoff: int) -> dict[str, float]:
    if len(values) == 0:
        return dict(mean=float("nan"), stdev=float("nan"), min=float("nan"), max=float("nan"), frac_below=float("nan"))
    m = mean(values)
    # 標準偏差は「サンプル標準偏差」を使うことが多いが、ここでは set数が小さいため母標準偏差(pstdev)も妥当。
    # レポートではどちらを使ったか明記すればOK。
    sd = pstdev(values) if len(values) >= 2 else 0.0
    frac = sum(1 for v in values if v < bankrupt_cutoff) / len(values)
    return dict(mean=m, stdev=sd, min=min(values), max=max(values), frac_below=frac)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=int, default=10, help="各条件を何セット繰り返すか（デフォルト10）")
    ap.add_argument("--games_list", type=str, default="1000,10000,25000", help="Qの games をカンマ区切りで指定")
    ap.add_argument("--decks_list", type=str, default="2,3,4", help="デッキ数をカンマ区切りで指定")
    ap.add_argument("--shuffle_list", type=str, default="20,60,120,200", help="シャッフル間隔をカンマ区切りで指定")
    ap.add_argument("--shuffle_threshold", type=int, default=30)
    ap.add_argument("--include_rand", action="store_true", help="RAND も比較に含める")
    ap.add_argument("--bankrupt_cutoff", type=int, default=9000, help="破産（元本90%割れ）とみなす所持金閾値")
    ap.add_argument("--timeout_sec", type=int, default=600, help="1セットあたりのタイムアウト秒")
    args = ap.parse_args()

    sets = args.sets
    games_list = parse_int_list(args.games_list)
    decks_list = parse_int_list(args.decks_list)
    shuffle_list = parse_int_list(args.shuffle_list)

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_path = f"runs_{ts}.csv"
    summary_path = f"summary_{ts}.csv"

    # 走らせる条件を作る
    conds: list[Cond] = []
    for n_decks in decks_list:
        for shuffle_interval in shuffle_list:
            for g in games_list:
                conds.append(Cond("Q", g, n_decks, shuffle_interval, args.shuffle_threshold))
            if args.include_rand:
                conds.append(Cond("RAND", 0, n_decks, shuffle_interval, args.shuffle_threshold))

    # 実行
    with open(runs_path, "w", newline="", encoding="utf-8") as f_runs:
        w = csv.writer(f_runs)
        w.writerow(["cond_id", "set_id", "player_type", "train_games", "n_decks", "shuffle_interval", "shuffle_threshold", "final_money"])

        all_results: dict[Cond, list[int]] = {c: [] for c in conds}

        for i, cond in enumerate(conds, 1):
            print(f"[{i}/{len(conds)}] {cond}", flush=True)

            for s in range(1, sets + 1):
                env = os.environ.copy()
                env["BJ_N_DECKS"] = str(cond.n_decks)
                env["BJ_SHUFFLE_INTERVAL"] = str(cond.shuffle_interval)
                env["BJ_SHUFFLE_THRESHOLD"] = str(cond.shuffle_threshold)

                dealer_cmd = [sys.executable, "dealer.py"]

                if cond.player_type == "Q":
                    player_cmd = [sys.executable, "ai_player_Q.py", "--games", str(cond.train_games), "--history", os.devnull]
                else:
                    # RAND は train_games=0 の扱い。評価のゲーム回数は games_list の最小値(通常1000)に合わせるのが自然
                    eval_games = games_list[0] if len(games_list) > 0 else 1000
                    player_cmd = [sys.executable, "ai_player_rand.py", "--games", str(eval_games), "--history", os.devnull]

                money, _out = run_one(dealer_cmd, player_cmd, env, timeout_sec=args.timeout_sec)
                all_results[cond].append(money)

                w.writerow([i, s, cond.player_type, cond.train_games, cond.n_decks, cond.shuffle_interval, cond.shuffle_threshold, money])
                f_runs.flush()

    # 集計
    with open(summary_path, "w", newline="", encoding="utf-8") as f_sum:
        w = csv.writer(f_sum)
        w.writerow(["player_type", "train_games", "n_decks", "shuffle_interval", "shuffle_threshold", "mean", "stdev", "min", "max", "frac_below_9000"])

        for cond in conds:
            vals = all_results[cond]
            s = summarize(vals, bankrupt_cutoff=args.bankrupt_cutoff)
            w.writerow([
                cond.player_type,
                cond.train_games,
                cond.n_decks,
                cond.shuffle_interval,
                cond.shuffle_threshold,
                f"{s['mean']:.2f}",
                f"{s['stdev']:.2f}",
                int(s["min"]),
                int(s["max"]),
                f"{s['frac_below']:.2f}",
            ])

    print("\nDONE")
    print(f"  runs   : {runs_path}")
    print(f"  summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
