"""Roofline 図: 実測上限（ceilings_cpu.csv）に summary_cpu.csv の decode・prefill 実効値を重ねる。

rows_cpu.csv があれば、細長い GEMM（行数 r、演算強度 r/2 FLOP/B @fp32）の実測を灰色の折れ線で重ねる。
使い方（プロジェクトルートで、summarize.py の後）: python src/roofline.py [--threads 4] → data/results/roofline_cpu.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bench_cpu import OUT

# 既定カテゴリ配色の slot 1〜4（validate_palette.js で CVD 分離 PASS、コントラストは WARN のため凡例＋直接ラベルを併用）
COLOR = {"vanilla_MHA": "#257de0", "vanilla_GQA8": "#f47230", "photon_hier": "#00b894", "photon_rec": "#f2a600"}
MARKER = {1: "o", 4: "s"}
OFFSET = {"vanilla_MHA": (-7, 6), "vanilla_GQA8": (7, -12), "photon_hier": (-7, 6), "photon_rec": (7, -12)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    t = ap.parse_args().threads
    s = pd.read_csv(OUT / "summary_cpu.csv")
    s = s[(s.threads == t) & (s.dtype == "float32")]
    c = pd.read_csv(OUT / "ceilings_cpu.csv").groupby("threads").last().loc[t]
    bw, peak = max(c.read_gbs, c.gemv_gbs), c.gemm4096_gflops

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4), sharex=True, sharey=True)
    I = np.logspace(-1, 3.7, 200)
    for i, (reg, (p, n)) in enumerate({"PF": (2048, 128), "DE": (128, 2048)}.items()):
        for ax, phase, title in ((axes[i, 0], "dec", "decode"), (axes[i, 1], "pf", "prefill")):
            ax.plot(I, np.minimum(bw * I, peak), color="#444", lw=2, zorder=1)
            ax.text(0.12, bw * 0.12 * 1.3, f"DRAM {bw:.0f} GB/s", color="#444", fontsize=8)
            ax.text(I[-1], peak * 1.1, f"GEMM {peak:.0f} GFLOP/s", color="#444", fontsize=8, ha="right")
            for _, r in s[s.regime == reg].iterrows():
                x, y = r[f"{phase}_intensity"], r["dec_gflops_eff" if phase == "dec" else "prefill_gflops_eff"]
                ax.scatter(x, y, s=64, marker=MARKER[r.batch], color=COLOR[r.model], edgecolor="white", lw=1.5,
                           alpha=0.85, zorder=3)
                if r.batch == 1:
                    ax.annotate(r.model, (x, y), xytext=OFFSET[r.model], textcoords="offset points", fontsize=8,
                                color="#222", ha="right" if OFFSET[r.model][0] < 0 else "left")
            ax.set(xscale="log", yscale="log", title=f"{title}, {reg} (prompt {p}, gen {n})")
            ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[i, 0].set_ylabel("achieved GFLOP/s (measured)")
    for ax in axes[1]:
        ax.set_xlabel("arithmetic intensity, FLOP/byte (layer-1 model)")
    fig.suptitle(f"Roofline, Mac M3 CPU, threads={t}, fp32 (ceilings measured)", fontsize=11)
    rows = OUT / "rows_cpu.csv"
    if rows.exists():
        rw = pd.read_csv(rows)
        rw = rw[rw.threads == t].groupby("rows").last().reset_index()
        for ax in axes[:, 0]:
            ax.plot(rw.rows / 2, rw.gflops, color="#9c9c9c", lw=2, marker="D", ms=5, zorder=2)
            for _, r in rw.iterrows():
                ax.annotate(f"r={r.rows:.0f}", (r.rows / 2, r.gflops), xytext=(4, 4), textcoords="offset points",
                            fontsize=7, color="#666")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", color=v, ms=8, label=k) for k, v in COLOR.items()]
    h += [Line2D([], [], ls="", marker=m, color="#666", ms=7, label=f"B={b}") for b, m in MARKER.items()]
    if rows.exists():
        h.append(Line2D([], [], color="#9c9c9c", lw=2, marker="D", ms=5, label="F.linear, r rows x 436 MB"))
    fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "roofline_cpu.png", dpi=200)
    print(f"wrote {OUT / 'roofline_cpu.png'}")


if __name__ == "__main__":
    main()
