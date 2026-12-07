"""記事用の図（系列長スイープ、gen=128、fp32、threads=4）。Roofline は roofline.py が出す（図3）。

  fig1_flops.png      計算量：prefill FLOPs と decode FLOPs/token（解析値）× 系列長
  fig2_memory.png     メモリ：KV 容量と decode bytes/token（解析値）× 系列長
  fig4_speedup.png    vanilla_MHA に対する速度比：予測（破線・点線）と実測（実線、3回の最小〜最大を帯で表示。
                      帯は各モデル自身のばらつきで、分母は vanilla_MHA の中央値）
  fig5_ms_per_tok.png decode の 1トークン時間の絶対値：実測と形状考慮の予測
  fig6_pred_error.png decode 時間の予測誤差：通常の Roofline と形状考慮
  fig7_bw_rows.png    形状考慮の予測に使った実効帯域 BW_eff(r)（独立 microbenchmark）

使い方（プロジェクトルートで、summarize.py の後）: python src/figures.py → data/results/fig*.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cost_model as cm
from bench_cpu import OUT, predicted
from roofline import COLOR

MODELS = list(COLOR)  # MHA, GQA8, HierGen, RecGen（色は roofline.py と共通）
LABEL = {"vanilla_MHA": "Vanilla MHA", "vanilla_GQA8": "Vanilla GQA8", "photon_hier": "PHOTON HierGen",
         "photon_rec": "PHOTON RecGen"}
GEN, MEASURED_MAX = 128, 4096
SEQ = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]  # 解析値はこの範囲。実測は 4096 まで


def style(ax, xlabel, ylabel, logy=True, xticks=SEQ):
    ax.set_xscale("log", base=2)
    ax.set_xticks(xticks, [f"{x:,}" for x in xticks], fontsize=8)
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))  # 1桁しか無い軸でも目盛りを出す
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def measured_range(ax):
    ax.axvline(MEASURED_MAX, color="#9c9c9c", lw=1, ls=":")
    ax.text(MEASURED_MAX, ax.get_ylim()[1], " measured\n range ends", fontsize=7, color="#666", va="top")


def end_label(ax, x, y, m, text=None):
    """線の右端ラベルを予約する。実際の配置は style() で、重ならないよう縦に押し広げて行う。"""
    ax.__dict__.setdefault("_end_labels", []).append((x, y, text or LABEL[m]))


def place_labels(ax, gap_pt=9):
    items = sorted(ax.__dict__.pop("_end_labels", []), key=lambda t: t[1])
    to_pt = 72 / ax.figure.dpi
    ys = [ax.transData.transform((x, y))[1] * to_pt for x, y, _ in items]
    pos = []
    for y in ys:  # 下から順に、直前のラベルと gap_pt 以上離す
        pos.append(max(y, pos[-1] + gap_pt) if pos else y)
    shift = (sum(ys) - sum(pos)) / len(pos) if pos else 0  # 全体を元の重心へ戻す
    for (x, y, t), y0, yp in zip(items, ys, pos):
        ax.annotate(t, (x, y), xytext=(4, yp + shift - y0), textcoords="offset points", fontsize=7, color="#222",
                    va="center")


def analytic(m, p, b=1):
    cm.BYTES = 4  # 実測と同じ fp32
    pf, dec, kv = predicted(m, p, GEN, b)
    ntok = b * (GEN - 1 if m.startswith("vanilla") else GEN)
    return {"pf_gflop": pf[0] / 1e9, "dec_mflop_tok": dec[0] / ntok / 1e6, "kv_gib": kv / 2**30,
            "w_mb_tok": dec[1] / ntok / 1e6, "kv_mb_tok": dec[2] / ntok / 1e6}


def fig1_fig2():
    a = pd.DataFrame([{"model": m, "seq": p, **analytic(m, p)} for m in MODELS for p in SEQ])
    for fname, panels in (
            ("fig1_flops.png", [("pf_gflop", "prefill GFLOP (B=1)", "prompt length"),
                                ("dec_mflop_tok", "decode MFLOP / token (B=1)", "prompt length (gen=128)")]),
            ("fig2_memory.png", [("kv_gib", "KV cache GiB / sequence (fp32)", "prompt length (+128 generated)"),
                                 (None, "decode MB / token (fp32, B=1)", "prompt length (gen=128)")])):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, (col, ylabel, xlabel) in zip(axes, panels):
            for m in MODELS:
                d = a[a.model == m]
                if col:
                    ax.plot(d.seq, d[col], color=COLOR[m], lw=2, marker="o", ms=4)
                    if not (col == "pf_gflop" and m == "photon_rec"):  # prefill は Hier と Rec が同一
                        end_label(ax, d.seq.iloc[-1], d[col].iloc[-1], m,
                                  "PHOTON (Hier = Rec)" if col == "pf_gflop" and m == "photon_hier" else None)
                else:  # bytes/token は重み（一定）+ KV（系列長に比例）。合計を実線、重みのみを点線
                    tot = d.w_mb_tok + d.kv_mb_tok
                    ax.plot(d.seq, tot, color=COLOR[m], lw=2, marker="o", ms=4)
                    ax.plot(d.seq, d.w_mb_tok, color=COLOR[m], lw=1.2, ls=":")
                    end_label(ax, d.seq.iloc[-1], tot.iloc[-1], m)
            style(ax, xlabel, ylabel)
            ax.set_xlim(SEQ[0] / 1.2, SEQ[-1] * 4)
            measured_range(ax)
        if fname == "fig2_memory.png":
            axes[1].text(0.02, 0.97, "solid: weights + KV, dotted: weights only", transform=axes[1].transAxes,
                         fontsize=7, color="#666", va="top")
        fig.suptitle("Layer-1 analytic model (600M configuration)", fontsize=11)
        fig.tight_layout()
        save(fig, fname)


def save(fig, name):
    fig.canvas.draw()  # レイアウトと軸範囲（sharey を含む）を確定させてからラベルを置く
    for ax in fig.axes:
        place_labels(ax)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def raw_sweep():
    """系列長スイープの生データ。rep ごとの速度比 = vanilla_MHA の中央値 / その rep の値。
    rep 番号での組は使わない（GQA8 は別の時刻に再計測しており、同じ番号でも同時刻の組ではない）。"""
    r = pd.read_csv(OUT / "bench_cpu.csv")
    r = r[r.regime.str.fullmatch(rf"P\d+G{GEN}") & (r.dtype == "float32") & (r.threads == 4)].copy()
    r["prompt"] = r.regime.str.extract(r"P(\d+)G")[0].astype(int)
    r = r.groupby(["model", "batch", "prompt", "rep"]).last().reset_index()  # 同じ rep の重複は最後の行
    base = r[r.model == "vanilla_MHA"].groupby(["batch", "prompt"])[["prefill_s", "ms_per_tok"]].median()
    k = pd.MultiIndex.from_frame(r[["batch", "prompt"]])
    r["pf_speedup"] = base.prefill_s.reindex(k).values / r.prefill_s
    r["dec_speedup"] = base.ms_per_tok.reindex(k).values / r.ms_per_tok
    return r


def summary_sweep():
    s = pd.read_csv(OUT / "summary_cpu.csv")
    s = s[s.regime.str.fullmatch(rf"P\d+G{GEN}") & (s.dtype == "float32") & (s.threads == 4)].copy()
    s["prompt"] = s.prompt.astype(int)
    return s


def band(ax, raw, m, b, col):
    """実測：中央値を実線、3回の最小〜最大を帯。"""
    g = raw[(raw.model == m) & (raw.batch == b)].groupby("prompt")[col]
    ax.fill_between(g.min().index, g.min(), g.max(), color=COLOR[m], alpha=0.2, lw=0)
    ax.plot(g.median().index, g.median(), color=COLOR[m], lw=2, marker="o", ms=5)
    return g.median()


def fig4(raw, s):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for j, b in enumerate((1, 4)):
        for i, (phase, mcol, pcols) in enumerate((
                ("prefill", "pf_speedup", [("pf_speedup_pred", "--")]),
                ("decode", "dec_speedup", [("dec_speedup_pred_shape", "--"), ("dec_speedup_pred", ":")]))):
            ax = axes[i, j]
            for m in MODELS[1:]:
                med = band(ax, raw, m, b, mcol)
                d = s[(s.model == m) & (s.batch == b)].sort_values("prompt")
                for pc, ls in pcols:
                    ax.plot(d.prompt, d[pc], color=COLOR[m], lw=1.5, ls=ls)
                end_label(ax, med.index[-1], med.iloc[-1], m)
            ax.axhline(1, color="#9c9c9c", lw=1)
            style(ax, "prompt length (gen=128)" if i else "", f"{phase} speedup vs Vanilla MHA")
            ax.set_title(f"{phase}, B={b}", fontsize=10)
            ax.set_xlim(100, MEASURED_MAX * 2.2)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#444", lw=2, marker="o", label="measured (median; band = min–max of 3 runs)"),
         Line2D([], [], color="#444", lw=1.5, ls="--", label="predicted: prefill FLOPs ratio / decode shape-aware"),
         Line2D([], [], color="#444", lw=1.5, ls=":", label="predicted: decode single roofline")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Speedup over Vanilla MHA (Mac M3 CPU, OpenBLAS, fp32, threads=4)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig4_speedup.png")


def fig5(raw, s):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, b in zip(axes, (1, 4)):
        for m in MODELS:
            med = band(ax, raw, m, b, "ms_per_tok")
            d = s[(s.model == m) & (s.batch == b)].sort_values("prompt")
            ntok = d.decode_s / d.ms_per_tok  # 実測と同じトークン数で予測の ms/token を出す
            ax.plot(d.prompt, d.pred_dec_s_shape / ntok, color=COLOR[m], lw=1.5, ls="--")
            end_label(ax, med.index[-1], med.iloc[-1], m)
        style(ax, "prompt length (gen=128)", "decode ms / token" if b == 1 else "")
        ax.set_title(f"B={b}  (solid: measured, dashed: shape-aware prediction)", fontsize=10)
        ax.set_xlim(100, MEASURED_MAX * 2.2)
    fig.tight_layout()
    save(fig, "fig5_ms_per_tok.png")


def fig6(s):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, b in zip(axes, (1, 4)):
        for m in MODELS:
            d = s[(s.model == m) & (s.batch == b)].sort_values("prompt")
            ax.plot(d.prompt, 100 * d.err_shape, color=COLOR[m], lw=2, marker="o", ms=5)
            ax.plot(d.prompt, 100 * d.err_roofline, color=COLOR[m], lw=1.5, ls=":", marker="o", ms=3)
            end_label(ax, d.prompt.iloc[-1], 100 * d.err_shape.iloc[-1], m)
        ax.axhline(0, color="#444", lw=1)
        style(ax, "prompt length (gen=128)", "decode time error, % (pred / meas − 1)" if b == 1 else "", logy=False)
        ax.set_title(f"B={b}  (solid: shape-aware, dotted: single roofline)", fontsize=10)
        ax.set_xlim(100, MEASURED_MAX * 2.2)
    fig.tight_layout()
    save(fig, "fig6_pred_error.png")


def fig7():
    rows = pd.read_csv(OUT / "rows_cpu.csv")
    c = pd.read_csv(OUT / "ceilings_cpu.csv").groupby("threads").last().loc[4]
    d = rows[rows.threads == 4].groupby("rows").gbs.last()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(d.index, d.values, color="#257de0", lw=2, marker="o", ms=6)
    for r, v in d.items():
        ax.annotate(f"{v:.0f}", (r, v), xytext=(0, 7), textcoords="offset points", fontsize=8, ha="center")
    bw = max(c.read_gbs, c.gemv_gbs)
    ax.axhline(bw, color="#444", lw=1.5, ls="--")
    ax.text(d.index[-1], bw, f"BW_dram {bw:.0f} GB/s (single roofline)", fontsize=8, ha="right", va="bottom", color="#444")
    style(ax, "GEMM rows r (batch × parallel chunks × prefix)", "effective weight bandwidth, GB/s", logy=False,
          xticks=list(d.index))
    ax.set_ylim(0, bw * 1.2)
    ax.set_title("BW_eff(r): F.linear, 436 MB fp32 weight, OpenBLAS, threads=4", fontsize=9)
    fig.tight_layout()
    save(fig, "fig7_bw_rows.png")


def main():
    fig1_fig2()
    raw, s = raw_sweep(), summary_sweep()
    assert set(raw.prompt) == set(s.prompt), "bench_cpu.csv と summary_cpu.csv の系列長が一致しない（summarize.py を再実行）"
    fig4(raw, s)
    fig5(raw, s)
    fig6(s)
    fig7()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("fig*.png"))))


if __name__ == "__main__":
    main()
