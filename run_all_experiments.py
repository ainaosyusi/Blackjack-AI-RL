#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all_experiments.py

目的:
- Q学習プレイヤー（ai_player_Q.py）とランダム（ai_player_rand.py）を、
  複数の環境条件（デッキ数・シャッフル間隔）と学習回数で自動実行し、
  1000ゲーム×10セットの最終所持金を収集してCSV/集計/LaTeX表を出力する。

前提:
- 同じディレクトリに以下があること:
  dealer.py, ai_player_Q.py, ai_player_rand.py, config.py, classes.py
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple


# -----------------------
# ユーティリティ
# -----------------------

MONEY_RE = re.compile(r"money:\s*([0-9]+)\s*\$")

def read_tail_text(path: Path, max_bytes: int = 200_000) -> str:
    """巨大ログでも読めるように末尾だけ読む"""
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        start = max(0, size - max_bytes)
        f.seek(start)
        data = f.read()
    try:
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return data.decode(errors="ignore")

def extract_last_money(log_path: Path) -> int:
    """プレイヤー出力ログから最後の money: XXX $ を拾う"""
    txt = read_tail_text(log_path)
    matches = MONEY_RE.findall(txt)
    if not matches:
        raise RuntimeError(f"最終所持金がログから見つかりません: {log_path}")
    return int(matches[-1])

def safe_terminate(proc: subprocess.Popen, timeout: float = 2.0) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout)

def patch_config_text(original: str, n_decks: int, shuffle_interval: int, shuffle_threshold: int) -> str:
    def repl(name: str, value: int, text: str) -> str:
        # 例: N_DECKS = 2
        return re.sub(rf"^{name}\s*=\s*.+$", f"{name} = {value}", text, flags=re.MULTILINE)

    txt = original
    txt = repl("N_DECKS", n_decks, txt)
    txt = repl("SHUFFLE_INTERVAL", shuffle_interval, txt)
    txt = repl("SHUFFLE_THRESHOLD", shuffle_threshold, txt)
    return txt

@dataclass(frozen=True)
class EnvCond:
    n_decks: int
    shuffle_interval: int
    shuffle_threshold: int

    def tag(self) -> str:
        return f"d{self.n_decks}_si{self.shuffle_interval}_st{self.shuffle_threshold}"

@dataclass(frozen=True)
class RunCond:
    player_type: str         # "Q" or "RAND"
    train_games: int         # for Q only, else 0
    env: EnvCond

# -----------------------
# 集計
# -----------------------

def summarize(final_moneys: List[int], initial_money: int = 10000) -> Dict[str, float]:
    mean = statistics.mean(final_moneys)
    stdev = statistics.pstdev(final_moneys) if len(final_moneys) >= 2 else 0.0
    mn = min(final_moneys)
    mx = max(final_moneys)
    frac_below = sum(1 for m in final_moneys if m < int(0.9 * initial_money)) / len(final_moneys)
    return {
        "mean": float(mean),
        "stdev": float(stdev),
        "min": float(mn),
        "max": float(mx),
        "frac_below_9000": float(frac_below),
    }

def latex_table_training(summary_rows: List[Dict[str, str]]) -> str:
    # summary_rows: {train_games, mean, stdev, min, max, frac_below_9000}
    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{学習回数の違いによる性能比較（1000ゲーム$\times$10セット）}")
    lines.append(r"  \label{tab:train_comp}")
    lines.append(r"  \begin{tabular}{lrrrrr}")
    lines.append(r"    \hline")
    lines.append(r"    学習回数 $N$ & 平均$\bar{M}$ & 標準偏差$s$ & 最小$\min$ & 最大$\max$ & $M<9000$の割合 \\")
    lines.append(r"    \hline")
    for row in summary_rows:
        lines.append(
            f"    {row['train_games']} & {row['mean']} & {row['stdev']} & {row['min']} & {row['max']} & {row['frac_below_9000']} \\\\"
        )
    lines.append(r"    \hline")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)

def latex_table_env(summary_rows: List[Dict[str, str]], caption: str, label: str) -> str:
    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"  \centering")
    lines.append(rf"  \caption{{{caption}}}")
    lines.append(rf"  \label{{{label}}}")
    lines.append(r"  \begin{tabular}{lrrrrr}")
    lines.append(r"    \hline")
    lines.append(r"    条件（デッキ数, シャッフル間隔） & 平均$\bar{M}$ & 標準偏差$s$ & 最小$\min$ & 最大$\max$ & $M<9000$の割合 \\")
    lines.append(r"    \hline")
    for row in summary_rows:
        lines.append(
            f"    {row['cond']} & {row['mean']} & {row['stdev']} & {row['min']} & {row['max']} & {row['frac_below_9000']} \\\\"
        )
    lines.append(r"    \hline")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# -----------------------
# メイン：実験ランナー
# -----------------------

def run_player(cmd: List[str], cwd: Path, log_path: Path) -> int:
    """
    プレイヤーを起動して終了まで待ち、ログから最終所持金を抽出して返す。
    ログは巨大になるのでファイルに落とす。
    """
    with log_path.open("w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"player failed: {cmd} (see {log_path})")
    return extract_last_money(log_path)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=int, default=10, help="1条件あたりのセット数（デフォルト10）")
    ap.add_argument("--games_per_set", type=int, default=1000, help="1セットのゲーム数（デフォルト1000）")
    ap.add_argument("--train_games", type=int, nargs="+", default=[1000, 10000, 25000],
                    help="Q学習の学習ゲーム数（複数指定可）")
    ap.add_argument("--decks", type=int, nargs="+", default=[2, 3, 4],
                    help="比較するデッキ数（複数指定可）")
    ap.add_argument("--shuffle_long", type=int, default=60,
                    help="『シャッフル頻度を長く』の値（デフォルト60）")
    ap.add_argument("--include_baseline", action="store_true",
                    help="デッキ2・シャッフル20（デフォルト）を環境比較に必ず含める")
    ap.add_argument("--threshold", type=int, default=30,
                    help="SHUFFLE_THRESHOLD（デフォルト30）")
    ap.add_argument("--outdir", type=str, default="exp_out",
                    help="出力ディレクトリ（デフォルトexp_out）")
    ap.add_argument("--no_rand", action="store_true",
                    help="randベースラインを回さない（時間短縮用）")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    dealer_py = base / "dealer.py"
    q_py = base / "ai_player_Q.py"
    rand_py = base / "ai_player_rand.py"
    config_py = base / "config.py"

    for p in [dealer_py, q_py, rand_py, config_py]:
        if not p.exists():
            raise FileNotFoundError(f"必要ファイルが見つかりません: {p}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_csv = outdir / f"raw_results_{timestamp}.csv"
    sum_csv = outdir / f"summary_{timestamp}.csv"
    tex_out = outdir / f"tables_{timestamp}.tex"

    # config.py を安全に書き換えるためバックアップ
    original_config = config_py.read_text(encoding="utf-8")

    # 環境条件リスト構築
    envs: List[EnvCond] = []
    if args.include_baseline:
        envs.append(EnvCond(n_decks=2, shuffle_interval=20, shuffle_threshold=args.threshold))
    # “長いシャッフル” 側
    for d in args.decks:
        envs.append(EnvCond(n_decks=d, shuffle_interval=args.shuffle_long, shuffle_threshold=args.threshold))

    # 重複除去（順序維持）
    seen = set()
    uniq_envs = []
    for e in envs:
        if e.tag() not in seen:
            uniq_envs.append(e)
            seen.add(e.tag())
    envs = uniq_envs

    # 出力：生データ
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["player_type", "train_games", "n_decks", "shuffle_interval", "shuffle_threshold", "set_id", "final_money"])

    # 全条件を実行
    summaries: List[Dict[str, str]] = []

    try:
        for env in envs:
            # config差し替え
            patched = patch_config_text(original_config, env.n_decks, env.shuffle_interval, env.shuffle_threshold)
            config_py.write_text(patched, encoding="utf-8")

            # dealer 起動（この環境条件で固定）
            dealer_log = outdir / f"dealer_{env.tag()}_{timestamp}.log"
            with dealer_log.open("w", encoding="utf-8") as df:
                dealer_proc = subprocess.Popen([sys.executable, str(dealer_py)], cwd=str(base), stdout=df, stderr=subprocess.STDOUT)

            time.sleep(0.7)  # dealer待ち（必要なら増やす）

            # ---- Q学習：学習回数ごと ----
            for tg in args.train_games:
                qt_path = outdir / f"qtable_{env.tag()}_train{tg}_{timestamp}.pkl"
                hist_train = outdir / f"hist_train_{env.tag()}_{tg}_{timestamp}.csv"
                train_log = outdir / f"train_{env.tag()}_{tg}_{timestamp}.log"

                # 学習（1回だけ）
                cmd_train = [
                    sys.executable, str(q_py),
                    "--games", str(tg),
                    "--history", str(hist_train),
                    "--save", str(qt_path),
                ]
                with train_log.open("w", encoding="utf-8") as lf:
                    pr = subprocess.run(cmd_train, cwd=str(base), stdout=lf, stderr=subprocess.STDOUT)
                if pr.returncode != 0:
                    raise RuntimeError(f"Q training failed: {cmd_train} (see {train_log})")

                # 評価（testmode固定）：1000ゲーム×sets回
                final_moneys: List[int] = []
                for s in range(1, args.sets + 1):
                    hist_eval = outdir / f"hist_eval_Q_{env.tag()}_train{tg}_set{s}_{timestamp}.csv"
                    eval_log = outdir / f"eval_Q_{env.tag()}_train{tg}_set{s}_{timestamp}.log"
                    cmd_eval = [
                        sys.executable, str(q_py),
                        "--games", str(args.games_per_set),
                        "--history", str(hist_eval),
                        "--load", str(qt_path),
                        "--testmode",
                    ]
                    m = run_player(cmd_eval, cwd=base, log_path=eval_log)
                    final_moneys.append(m)

                    with raw_csv.open("a", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(["Q", tg, env.n_decks, env.shuffle_interval, env.shuffle_threshold, s, m])

                stats = summarize(final_moneys, initial_money=10000)
                summaries.append({
                    "player_type": "Q",
                    "train_games": str(tg),
                    "n_decks": str(env.n_decks),
                    "shuffle_interval": str(env.shuffle_interval),
                    "shuffle_threshold": str(env.shuffle_threshold),
                    "mean": f"{stats['mean']:.2f}",
                    "stdev": f"{stats['stdev']:.2f}",
                    "min": f"{stats['min']:.0f}",
                    "max": f"{stats['max']:.0f}",
                    "frac_below_9000": f"{stats['frac_below_9000']:.2f}",
                })

            # ---- RAND（ベースライン） ----
            if not args.no_rand:
                final_moneys: List[int] = []
                for s in range(1, args.sets + 1):
                    hist_eval = outdir / f"hist_eval_RAND_{env.tag()}_set{s}_{timestamp}.csv"
                    eval_log = outdir / f"eval_RAND_{env.tag()}_set{s}_{timestamp}.log"
                    cmd_eval = [
                        sys.executable, str(rand_py),
                        "--games", str(args.games_per_set),
                        "--history", str(hist_eval),
                    ]
                    m = run_player(cmd_eval, cwd=base, log_path=eval_log)
                    final_moneys.append(m)

                    with raw_csv.open("a", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(["RAND", 0, env.n_decks, env.shuffle_interval, env.shuffle_threshold, s, m])

                stats = summarize(final_moneys, initial_money=10000)
                summaries.append({
                    "player_type": "RAND",
                    "train_games": "0",
                    "n_decks": str(env.n_decks),
                    "shuffle_interval": str(env.shuffle_interval),
                    "shuffle_threshold": str(env.shuffle_threshold),
                    "mean": f"{stats['mean']:.2f}",
                    "stdev": f"{stats['stdev']:.2f}",
                    "min": f"{stats['min']:.0f}",
                    "max": f"{stats['max']:.0f}",
                    "frac_below_9000": f"{stats['frac_below_9000']:.2f}",
                })

            # dealer停止（この環境条件を終えたら停止）
            safe_terminate(dealer_proc)
            time.sleep(0.3)

        # summary CSV 出力
        with sum_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["player_type","train_games","n_decks","shuffle_interval","shuffle_threshold",
                            "mean","stdev","min","max","frac_below_9000"]
            )
            w.writeheader()
            w.writerows(summaries)

        # LaTeX表の出力（学習回数比較＆環境比較に使える形）
        # ここでは「デッキ2・シャッフル20」の条件があれば、それを “学習回数比較表” に優先採用
        baseline_env = None
        for e in envs:
            if e.n_decks == 2 and e.shuffle_interval == 20:
                baseline_env = e
                break
        if baseline_env is None:
            baseline_env = envs[0]

        # 学習回数表（Qのみ、baseline_envで作る）
        train_rows = []
        for tg in args.train_games:
            row = next(
                (s for s in summaries
                 if s["player_type"] == "Q"
                 and s["train_games"] == str(tg)
                 and s["n_decks"] == str(baseline_env.n_decks)
                 and s["shuffle_interval"] == str(baseline_env.shuffle_interval)),
                None
            )
            if row:
                train_rows.append(row)

        # 環境比較表（Qは train_games 最大、RANDも同条件で並べる）
        best_tg = str(max(args.train_games))
        env_rows_q = []
        env_rows_r = []
        for e in envs:
            rq = next((s for s in summaries if s["player_type"]=="Q" and s["train_games"]==best_tg
                       and s["n_decks"]==str(e.n_decks) and s["shuffle_interval"]==str(e.shuffle_interval)), None)
            if rq:
                env_rows_q.append({
                    "cond": f"{e.n_decks} decks, interval={e.shuffle_interval}",
                    **rq
                })
            rr = next((s for s in summaries if s["player_type"]=="RAND"
                       and s["n_decks"]==str(e.n_decks) and s["shuffle_interval"]==str(e.shuffle_interval)), None)
            if rr:
                env_rows_r.append({
                    "cond": f"{e.n_decks} decks, interval={e.shuffle_interval}",
                    **rr
                })

        tex_parts = []
        if train_rows:
            tex_parts.append("% ---- Training size comparison (Q only, baseline env) ----")
            tex_parts.append(latex_table_training(train_rows))

        if env_rows_q:
            tex_parts.append("\n% ---- Environment comparison (Q, using max train_games) ----")
            # LaTeX表用に必要列だけにする
            rows = []
            for r in env_rows_q:
                rows.append({
                    "cond": r["cond"],
                    "mean": r["mean"],
                    "stdev": r["stdev"],
                    "min": r["min"],
                    "max": r["max"],
                    "frac_below_9000": r["frac_below_9000"],
                })
            tex_parts.append(latex_table_env(rows, caption="環境条件の違いによる性能比較（Q学習，学習回数最大）", label="tab:env_comp_q"))

        if env_rows_r:
            tex_parts.append("\n% ---- Environment comparison (RAND baseline) ----")
            rows = []
            for r in env_rows_r:
                rows.append({
                    "cond": r["cond"],
                    "mean": r["mean"],
                    "stdev": r["stdev"],
                    "min": r["min"],
                    "max": r["max"],
                    "frac_below_9000": r["frac_below_9000"],
                })
            tex_parts.append(latex_table_env(rows, caption="環境条件の違いによる性能比較（ランダム戦略）", label="tab:env_comp_rand"))

        tex_out.write_text("\n\n".join(tex_parts) + "\n", encoding="utf-8")

        print("=== DONE ===")
        print(f"raw:   {raw_csv}")
        print(f"sum:   {sum_csv}")
        print(f"latex: {tex_out}")

    finally:
        # configを必ず復元
        config_py.write_text(original_config, encoding="utf-8")


if __name__ == "__main__":
    main()
