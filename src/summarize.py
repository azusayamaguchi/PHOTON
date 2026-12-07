"""層2 集計: bench_cpu.csv を条件ごとの中央値にし、vanilla_MHA 比の実測速度比を層1の予測比と並べる。

予測比: decode は bytes/token の比（帯域律速を仮定）、prefill は FLOPs の比（演算律速を仮定）。
上限比: dec_bw_eff を同スレッド数の DRAM 帯域上限 max(read, gemv)、prefill_gflops_eff を GEMM 上限で割った値。

使い方（プロジェクトルートで）: python src/summarize.py  → data/results/summary_cpu.csv
"""
import pandas as pd

import cost_model as cm
from bench_cpu import OUT, predicted

KEYS = ["dtype", "threads", "regime", "batch", "model"]
REGIMES = {"PF": (2048, 128), "DE": (128, 2048)}


def pred_cost(r):
    cm.BYTES = 4 if r["dtype"] == "float32" else 2  # r.dtype は Series 自体の dtype になる
    p, n = REGIMES[r.regime]
    pf, dec, _ = predicted(r.model, p, n, r.batch)
    ntok = r.batch * (n - 1 if r.model.startswith("vanilla") else n)
    return pd.Series({"pred_pf_gflop": pf[0] / 1e9, "pred_mb_per_tok": (dec[1] + dec[2]) / ntok / 1e6,
                      "pf_intensity": pf[0] / (pf[1] + pf[2]), "dec_intensity": dec[0] / (dec[1] + dec[2])})


def main():
    df = pd.read_csv(OUT / "bench_cpu.csv")
    s = df.groupby(KEYS).agg(n=("rep", "size"), prefill_s=("prefill_s", "median"),
                             ms_per_tok=("ms_per_tok", "median"),
                             prefill_gflops_eff=("prefill_gflops_eff", "median"),
                             dec_bw_eff_gbs=("dec_bw_eff_gbs", "median"),
                             dec_gflops_eff=("dec_gflops_eff", "median")).reset_index()
    s = s.join(s.apply(pred_cost, axis=1))
    base = s[s.model == "vanilla_MHA"].set_index(KEYS[:-1])
    b = base.reindex(pd.MultiIndex.from_frame(s[KEYS[:-1]]))
    s["pf_speedup"] = b.prefill_s.values / s.prefill_s
    s["pf_speedup_pred"] = b.pred_pf_gflop.values / s.pred_pf_gflop
    s["dec_speedup"] = b.ms_per_tok.values / s.ms_per_tok
    s["dec_speedup_pred"] = b.pred_mb_per_tok.values / s.pred_mb_per_tok
    ceil = pd.read_csv(OUT / "ceilings_cpu.csv").groupby("threads").last()  # 再計測時は最新行を使う
    # a.sum は多スレッドで伸びず（M3 実測 64 GB/s 一定）、GEMV（436 MB）の方が高い帯域に届くため大きい方を上限とする
    s["dec_bw_frac_dram"] = s.dec_bw_eff_gbs / s.threads.map(ceil[["read_gbs", "gemv_gbs"]].max(axis=1))
    s["pf_frac_gemm"] = s.prefill_gflops_eff / s.threads.map(ceil.gemm4096_gflops)
    s.to_csv(OUT / "summary_cpu.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 3):
        print(s.drop(columns=["pred_pf_gflop", "pred_mb_per_tok"]))


if __name__ == "__main__":
    main()
