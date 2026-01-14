#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, csv, datetime as dt, os, re, statistics, subprocess, sys, time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict

MONEY_RE = re.compile(r"money:\s*([0-9]+)\s*\$")

def read_tail_text(path: Path, max_bytes: int = 200_000) -> str:
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        data = f.read()
    return data.decode("utf-8", errors="ignore")

def extract_last_money(log_path: Path) -> int:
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
        return re.sub(rf"^{name}\s*=\s*.+$", f"{name} = {value}", text, flags=re.MULTILINE)
    txt = original
    txt = repl("N_DECKS", n_decks, txt)
    txt = repl("SHUFFLE_INTERVAL", shuffle_interval, txt)
    txt = repl("SHUFFLE_THRESHOLD", shuffle_threshold, txt)
    return txt

def summarize(final_moneys: List[int], initial_money: int = 10000) -> Dict[str, float]:
    mean = statistics.mean(final_moneys)
    stdev = statistics.pstdev(final_moneys) if len(final_moneys) >= 2 else 0.0
    mn, mx = min(final_moneys), max(final_moneys)
    frac_below = sum(1 for m in final_moneys if m < int(0.9 * initial_money)) / len(final_moneys)
    return {"mean": mean, "stdev": stdev, "min": mn, "max": mx, "frac_below_9000": frac_below}

def run_player(cmd: List[str], cwd: Path, log_path: Path) -> int:
    with log_path.open("w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"player failed: {cmd} (see {log_path})")
    return extract_last_money(log_path)

@dataclass(frozen=True)
class EnvCond:
    n_decks: int
    shuffle_interval: int
    shuffle_threshold: int
    def tag(self) -> str:
        return f"d{self.n_decks}_si{self.shuffle_interval}_st{self.shuffle_threshold}"

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=int, default=10)
    ap.add_argument("--games_per_set", type=int, default=1000)
    ap.add_argument("--train_games", type=int, nargs="+", default=[1000, 10000, 25000])
    ap.add_argument("--decks", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--shuffle_intervals", type=int, nargs="+", default=[20, 60, 120, 200],
                    help="比較するシャッフル間隔（複数指定）")
    ap.add_argument("--threshold", type=int, default=30)
    ap.add_argument("--outdir", type=str, default="exp_out")
    ap.add_argument("--no_rand", action="store_true")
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

    original_config = config_py.read_text(encoding="utf-8")

    envs: List[EnvCond] = []
    for d in args.decks:
        for si in args.shuffle_intervals:
            envs.append(EnvCond(d, si, args.threshold))

    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["player_type", "train_games", "n_decks", "shuffle_interval", "shuffle_threshold", "set_id", "final_money"])

    summaries: List[Dict[str, str]] = []

    try:
        for env in envs:
            patched = patch_config_text(original_config, env.n_decks, env.shuffle_interval, env.shuffle_threshold)
            config_py.write_text(patched, encoding="utf-8")

            dealer_log = outdir / f"dealer_{env.tag()}_{timestamp}.log"
            with dealer_log.open("w", encoding="utf-8") as df:
                dealer_proc = subprocess.Popen([sys.executable, str(dealer_py)], cwd=str(base),
                                               stdout=df, stderr=subprocess.STDOUT)
            time.sleep(0.7)

            # Q: train_gamesごとに「学習→評価(sets回)」
            for tg in args.train_games:
                qt_path = outdir / f"qtable_{env.tag()}_train{tg}_{timestamp}.pkl"
                train_log = outdir / f"train_{env.tag()}_{tg}_{timestamp}.log"
                hist_train = outdir / f"hist_train_{env.tag()}_{tg}_{timestamp}.csv"

                cmd_train = [sys.executable, str(q_py), "--games", str(tg),
                             "--history", str(hist_train), "--save", str(qt_path)]
                with train_log.open("w", encoding="utf-8") as lf:
                    pr = subprocess.run(cmd_train, cwd=str(base), stdout=lf, stderr=subprocess.STDOUT)
                if pr.returncode != 0:
                    raise RuntimeError(f"Q training failed: see {train_log}")

                finals: List[int] = []
                for s in range(1, args.sets + 1):
                    eval_log = outdir / f"eval_Q_{env.tag()}_train{tg}_set{s}_{timestamp}.log"
                    hist_eval = outdir / f"hist_eval_Q_{env.tag()}_train{tg}_set{s}_{timestamp}.csv"
                    cmd_eval = [sys.executable, str(q_py), "--games", str(args.games_per_set),
                                "--history", str(hist_eval), "--load", str(qt_path), "--testmode"]
                    m = run_player(cmd_eval, cwd=base, log_path=eval_log)
                    finals.append(m)
                    with raw_csv.open("a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow(["Q", tg, env.n_decks, env.shuffle_interval, env.shuffle_threshold, s, m])

                st = summarize(finals, initial_money=10000)
                summaries.append({
                    "player_type": "Q", "train_games": str(tg),
                    "n_decks": str(env.n_decks), "shuffle_interval": str(env.shuffle_interval),
                    "shuffle_threshold": str(env.shuffle_threshold),
                    "mean": f"{st['mean']:.2f}", "stdev": f"{st['stdev']:.2f}",
                    "min": f"{st['min']:.0f}", "max": f"{st['max']:.0f}",
                    "frac_below_9000": f"{st['frac_below_9000']:.2f}",
                })

            # RAND: 環境ごとに評価だけ（sets回）
            if not args.no_rand:
                finals: List[int] = []
                for s in range(1, args.sets + 1):
                    eval_log = outdir / f"eval_RAND_{env.tag()}_set{s}_{timestamp}.log"
                    hist_eval = outdir / f"hist_eval_RAND_{env.tag()}_set{s}_{timestamp}.csv"
                    cmd = [sys.executable, str(rand_py), "--games", str(args.games_per_set), "--history", str(hist_eval)]
                    m = run_player(cmd, cwd=base, log_path=eval_log)
                    finals.append(m)
                    with raw_csv.open("a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow(["RAND", 0, env.n_decks, env.shuffle_interval, env.shuffle_threshold, s, m])

                st = summarize(finals, initial_money=10000)
                summaries.append({
                    "player_type": "RAND", "train_games": "0",
                    "n_decks": str(env.n_decks), "shuffle_interval": str(env.shuffle_interval),
                    "shuffle_threshold": str(env.shuffle_threshold),
                    "mean": f"{st['mean']:.2f}", "stdev": f"{st['stdev']:.2f}",
                    "min": f"{st['min']:.0f}", "max": f"{st['max']:.0f}",
                    "frac_below_9000": f"{st['frac_below_9000']:.2f}",
                })

            safe_terminate(dealer_proc)
            time.sleep(0.2)

        with sum_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["player_type","train_games","n_decks","shuffle_interval","shuffle_threshold",
                            "mean","stdev","min","max","frac_below_9000"]
            )
            w.writeheader()
            w.writerows(summaries)

        print("=== DONE ===")
        print(f"raw: {raw_csv}")
        print(f"sum: {sum_csv}")

    finally:
        config_py.write_text(original_config, encoding="utf-8")

if __name__ == "__main__":
    main()
