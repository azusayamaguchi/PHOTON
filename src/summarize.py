"""層2 集計: bench_cpu.csv を条件ごとの中央値にし、vanilla_MHA 比の実測速度比を層1の予測比と並べる。

予測比: decode は bytes/token の比（帯域律速を仮定）、prefill は FLOPs の比（演算律速を仮定）。
上限比: dec_bw_eff を同スレッド数の DRAM 帯域上限 max(read, gemv)、prefill_gflops_eff を GEMM 上限で割った値。
decode 時間の絶対予測（fp32 のみ。比較対象の microbenchmark が fp32 のため）:
  roofline: (重み + KV) / BW_dram
  shape:    Σ_r W_r / BW_eff(r) + KV / BW_dram。BW_eff(r) は rows_cpu.csv（独立計測）の値で、実測には合わせない。
  誤差 = 予測 / 実測 − 1。

使い方（プロジェクトルートで）: python src/summarize.py  → data/results/summary_cpu.csv
"""
import re

import pandas as pd

import cost_model as cm
from bench_cpu import OUT, predicted

KEYS = ["dtype", "threads", "regime", "batch", "model"]
REGIMES = {"PF": (2048, 128), "DE": (128, 2048)}


def prompt_gen(regime):
    """PF/DE か、系列長スイープの P{prompt}G{gen}。"""
    return REGIMES.get(regime) or tuple(map(int, re.fullmatch(r"P(\d+)G(\d+)", regime).groups()))


def bw_eff(rows_bw, r):
    """測定した行数のうち r 以下で最大のものの帯域。shortcut: r>16 は r=16 の値、行数スイープを広げたら更新。"""
    return rows_bw[max(k for k in rows_bw.index if k <= r)]


def pred_cost(r, bw_dram, rows_bw):
    cm.BYTES = 4 if r["dtype"] == "float32" else 2  # r.dtype は Series 自体の dtype になる
    p, n = prompt_gen(r.regime)
    cm.ROWS = {}
    pf, dec, kv = predicted(r.model, p, n, r.batch)
    by_rows, cm.ROWS = cm.ROWS, None
    ntok = r.batch * (n - 1 if r.model.startswith("vanilla") else n)
    fp32 = r["dtype"] == "float32"
    return pd.Series({
        "prompt": p, "gen": n, "kv_gib": kv / 2**30,
        "pred_pf_gflop": pf[0] / 1e9, "pred_mb_per_tok": (dec[1] + dec[2]) / ntok / 1e6,
        "pf_intensity": pf[0] / (pf[1] + pf[2]), "dec_intensity": dec[0] / (dec[1] + dec[2]),
        "pred_dec_s_roofline": (dec[1] + dec[2]) / bw_dram / 1e9 if fp32 else float("nan"),
        "pred_dec_s_shape": (sum(b / bw_eff(rows_bw, k) for k, b in by_rows.items()) + dec[2] / bw_dram) / 1e9
        if fp32 else float("nan"),
    })


def main():
    df = pd.read_csv(OUT / "bench_cpu.csv")
    s = df.groupby(KEYS).agg(n=("rep", "size"), prefill_s=("prefill_s", "median"),
                             decode_s=("decode_s", "median"), ms_per_tok=("ms_per_tok", "median"),
                             prefill_gflops_eff=("prefill_gflops_eff", "median"),
                             dec_bw_eff_gbs=("dec_bw_eff_gbs", "median"),
                             dec_gflops_eff=("dec_gflops_eff", "median")).reset_index()
    ceil = pd.read_csv(OUT / "ceilings_cpu.csv").groupby("threads").last()  # 再計測時は最新行を使う
    # a.sum は多スレッドで伸びず（M3 実測 64 GB/s 一定）、GEMV（436 MB）の方が高い帯域に届くため大きい方を上限とする
    dram = ceil[["read_gbs", "gemv_gbs"]].max(axis=1)
    rows = pd.read_csv(OUT / "rows_cpu.csv").groupby(["threads", "rows"]).gbs.last()
    s = s.join(s.apply(lambda r: pred_cost(r, dram[r.threads], rows[r.threads]), axis=1))
    s["err_roofline"] = s.pred_dec_s_roofline / s.decode_s - 1
    s["err_shape"] = s.pred_dec_s_shape / s.decode_s - 1
    base = s[s.model == "vanilla_MHA"].set_index(KEYS[:-1])
    b = base.reindex(pd.MultiIndex.from_frame(s[KEYS[:-1]]))
    s["pf_speedup"] = b.prefill_s.values / s.prefill_s
    s["pf_speedup_pred"] = b.pred_pf_gflop.values / s.pred_pf_gflop
    s["dec_speedup"] = b.ms_per_tok.values / s.ms_per_tok
    s["dec_speedup_pred"] = b.pred_mb_per_tok.values / s.pred_mb_per_tok
    tok_s = s.pred_dec_s_shape / (s.decode_s / s.ms_per_tok)  # 予測の 1トークンあたり時間（ntok は実測と同じ）
    s["dec_speedup_pred_shape"] = (b.pred_dec_s_shape.values / (b.decode_s.values / b.ms_per_tok.values)) / tok_s
    s["dec_bw_frac_dram"] = s.dec_bw_eff_gbs / s.threads.map(dram)
    s["pf_frac_gemm"] = s.prefill_gflops_eff / s.threads.map(ceil.gemm4096_gflops)
    s.to_csv(OUT / "summary_cpu.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 3):
        print(s.drop(columns=["pred_pf_gflop", "pred_mb_per_tok"]))


if __name__ == "__main__":
    main()
