"""層2: ランダム重みでの CPU 推論実測（Vanilla MHA/GQA、PHOTON HierGen/RecGen）。

cost_model.py と同じ生成スケジュールを実装し、実測時間から実効帯域・実効 GFLOPS を出して
層1の予測と照合する。計測は意図的に直列（並列実行は互いの帯域を奪い計測を汚すため）。

使い方（プロジェクトルートで）:
  python src/bench_cpu.py --check                 # 正しさの自己検査（数秒）
  python src/bench_cpu.py --ceilings              # 帯域・GEMM 上限の実測
  python src/bench_cpu.py --rows --threads 1 2 4  # 細長い GEMM（行数 1〜16）の実効帯域
  python src/bench_cpu.py --tiles --threads 4      # 重みをタイル分割した細長い GEMM（packing 仮説の検証）
  python src/bench_cpu.py --attn --threads 4       # decode attention の KV 実効帯域（MHA と GQA8 の実装比較）
  python src/bench_cpu.py --reps 3 --batches 1 4  # 本計測
  python src/bench_cpu.py --reps 3 --batches 1 4 --prompts 128 512 2048 4096 --gen 128  # 系列長スイープ

shortcut: RoPE は省略（コストは小さく、重み値に依存しない）。位置依存の品質評価（層3）では必要。
"""
import argparse
import csv
import os
import sys
import json
import platform
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import cost_model as cm

BLAS = re.search(r"BLAS_INFO=(\w+)", torch.__config__.show()).group(1)  # open / accelerate / mkl など
# BLAS 独自のスレッド数は起動時の環境変数でしか確実に効かない（OpenBLAS で確認、Accelerate は vecLib の変数）
BLAS_ENV = {"open": "OPENBLAS_NUM_THREADS", "accelerate": "VECLIB_MAXIMUM_THREADS"}.get(BLAS)
TAG = "" if BLAS == "open" else f"_{BLAS}"  # OpenBLAS 以外の結果は別ファイルに書く（列構成は同じ）
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/results"
D, V, C1, C2, R, MB = cm.D, cm.V, cm.C1, cm.C2, cm.R, cm.B


class Layer(nn.Module):
    def __init__(self, c: cm.Stack):
        super().__init__()
        self.h, self.kv, self.hd = c.d // c.head_dim, c.n_kv_heads, c.head_dim
        self.n1, self.n2 = nn.RMSNorm(c.d), nn.RMSNorm(c.d)
        self.q = nn.Linear(c.d, c.d, bias=False)
        self.k = nn.Linear(c.d, c.kv_dim, bias=False)
        self.v = nn.Linear(c.d, c.kv_dim, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)
        self.gate = nn.Linear(c.d, c.d_ff, bias=False)
        self.up = nn.Linear(c.d, c.d_ff, bias=False)
        self.down = nn.Linear(c.d_ff, c.d, bias=False)

    def forward(self, x, kc, vc, pos):
        """x: (rows, n, d)。kc/vc: 事前確保した (rows, kv, maxlen, hd)。pos: 新規位置の先頭。"""
        r, n, _ = x.shape
        h = self.n1(x)
        q = self.q(h).view(r, n, self.h, self.hd).transpose(1, 2)
        kc[:, :, pos:pos + n] = self.k(h).view(r, n, self.kv, self.hd).transpose(1, 2)
        vc[:, :, pos:pos + n] = self.v(h).view(r, n, self.kv, self.hd).transpose(1, 2)
        # pos==0 は is_causal で同値（明示マスクだと CPU で遅い経路に落ち prefill を過小評価する）
        mask = None if n == 1 or pos == 0 else torch.ones(n, pos + n, dtype=torch.bool).tril(pos)
        k, v = kc[:, :, :pos + n], vc[:, :, :pos + n]
        if n == 1 and self.kv != self.h:
            # GQA の decode は KV を共有する g ヘッドを長さ g のクエリ列として渡す。enable_gqa 経路は
            # KV 読み出しが減りきらない（Mac 実測 ctx≥2048 で 31〜43% 遅い、decision_log 参照）
            g = self.h // self.kv
            a = F.scaled_dot_product_attention(q.reshape(r, self.kv, g, self.hd), k, v).reshape(r, self.h, 1, self.hd)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=n > 1 and pos == 0,
                                               enable_gqa=self.kv != self.h)
        x = x + self.o(a.transpose(1, 2).reshape(r, n, -1))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Stack(nn.Module):
    def __init__(self, c: cm.Stack):
        super().__init__()
        self.c = c
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.n_layers))

    def cache(self, rows, maxlen, dtype):
        shape = (rows, self.c.n_kv_heads, maxlen, self.c.head_dim)
        return [(torch.empty(shape, dtype=dtype), torch.empty(shape, dtype=dtype)) for _ in self.layers]

    def forward(self, x, cache, pos):
        for layer, (kc, vc) in zip(self.layers, cache):
            x = layer(x, kc, vc, pos)
        return x


class Vanilla(nn.Module):
    def __init__(self, c: cm.Stack):
        super().__init__()
        self.emb, self.body = nn.Embedding(V, D), Stack(c)
        self.norm, self.head = nn.RMSNorm(D), nn.Linear(D, V, bias=False)

    def next_tok(self, h):
        return self.head(self.norm(h[:, -1])).argmax(-1)

    def generate(self, prompt, gen, dtype):
        b, p = prompt.shape
        cache = self.body.cache(b, p + gen, dtype)
        t0 = time.perf_counter()
        tok = self.next_tok(self.body(self.emb(prompt), cache, 0))
        t1 = time.perf_counter()
        for i in range(gen - 1):
            tok = self.next_tok(self.body(self.emb(tok)[:, None], cache, p + i))
        return t1 - t0, time.perf_counter() - t1


class Photon(nn.Module):
    """表10（600M）の構成。Converter は d→R·d の線形写像（パラメータ数は論文の1D convと一致）。"""

    def __init__(self):
        super().__init__()
        self.emb1 = nn.Embedding(V, D // C1)
        self.enc1, self.enc2, self.dec2, self.dec1 = (Stack(cm.PH) for _ in range(4))
        self.chunk2 = nn.Linear(C2 * D, D, bias=False)
        self.conv2, self.conv1 = nn.Linear(D, R * D, bias=False), nn.Linear(D, R * D, bias=False)
        self.emb, self.norm, self.head = nn.Embedding(V, D), nn.RMSNorm(D), nn.Linear(D, V, bias=False)

    def next_tok(self, h):
        return self.head(self.norm(h[:, -1])).argmax(-1)

    def generate(self, prompt, gen, dtype, recgen):
        b, p = prompt.shape
        m1, m2, G = p // C1, p // MB, gen // MB
        ce1 = self.enc1.cache(b, m1 + (0 if recgen else G * C2), dtype)
        ce2 = self.enc2.cache(b, m2 + G, dtype)
        c2, c1 = self.dec2.cache(b, R + C2, dtype), self.dec1.cache(b * C2, R + C1, dtype)

        t0 = time.perf_counter()
        x1 = self.enc1(self.emb1(prompt).view(b, m1, D), ce1, 0)
        xl = self.enc2(self.chunk2(x1.view(b, m2, C2 * D)), ce2, 0)[:, -1]
        t1 = time.perf_counter()
        if recgen:
            del ce1  # RecGen は prefill 後に最上位以外の大域キャッシュを捨てる
        for g in range(G):
            h = self.dec2(self.conv2(xl).view(b, R, D), c2, 0)
            lat = [h[:, -1]]
            for j in range(1, C2):
                lat.append(self.dec2(lat[-1][:, None], c2, R + j - 1)[:, -1])
            x1r = torch.stack(lat, 1)                                   # (b, C2, D) 再構成
            h = self.dec1(self.conv1(x1r.reshape(b * C2, D)).view(b * C2, R, D), c1, 0)
            toks = [self.next_tok(h)]                                   # C2 チャンク並列
            for j in range(1, C1):
                toks.append(self.next_tok(self.dec1(self.emb(toks[-1])[:, None], c1, R + j - 1)))
            if g == G - 1:
                break
            if recgen:
                src = x1r
            else:  # HierGen: 生成16トークンを Enc1 で再エンコード
                t = torch.stack(toks, 1).view(b, MB)
                src = self.enc1(self.emb1(t).view(b, C2, D), ce1, m1 + g * C2)
            xl = self.enc2(self.chunk2(src.reshape(b, 1, C2 * D)), ce2, m2 + g)[:, -1]
        return t1 - t0, time.perf_counter() - t1


MODELS = {
    "vanilla_MHA": lambda: Vanilla(cm.VANILLA["MHA"]),
    "vanilla_GQA8": lambda: Vanilla(cm.VANILLA["GQA8"]),
    "photon_hier": Photon,
    "photon_rec": Photon,
}


def predicted(name, p, n, b):
    if name.startswith("vanilla"):
        return cm.vanilla(cm.VANILLA[name.split("_")[1]], p, n, b)
    return cm.photon(p, n, b, recgen=name == "photon_rec")


@torch.inference_mode()
def check():
    torch.manual_seed(0)
    # 1. KV キャッシュ逐次計算 = 全系列一括計算（MHA と GQA、単一位置と複数位置の追加）
    for kv in (4, 2):
        s = Stack(cm.Stack(2, 64, 128, kv, 16)).double()
        x = torch.randn(3, 10, 64, dtype=torch.float64)
        full = s(x, s.cache(3, 10, torch.float64), 0)
        cache = s.cache(3, 10, torch.float64)
        parts = [s(x[:, :5], cache, 0), s(x[:, 5:8], cache, 5)] + [s(x[:, i:i + 1], cache, i) for i in (8, 9)]
        assert torch.allclose(full, torch.cat(parts, 1), atol=1e-10), f"KV cache mismatch kv={kv}"
    # 2. パラメータ数が論文の表と一致
    n = lambda m: sum(p.numel() for p in m.parameters())
    v = Vanilla(cm.VANILLA["MHA"])
    assert abs(n(v.body) - 504_418_304) / 504_418_304 < 1e-3, n(v.body)
    ph = n(Photon())
    assert abs(ph - 646_399_104) / 646_399_104 < 1e-3, ph
    # 3. 生成が最後まで走る（小さな長さ）
    for name in MODELS:
        m = MODELS[name]().eval()
        kw = {} if name.startswith("vanilla") else {"recgen": name == "photon_rec"}
        m.generate(torch.randint(V, (2, 32)), 32, torch.float32, **kw)
    print("check OK")


def set_threads(t):
    """OpenBLAS のスレッド数は torch.set_num_threads で変わらず、ctypes 経由も効かなかった（M3 実測）。
    起動時の環境変数（BLAS_ENV）だけが効くので、main がスレッド数ごとに別プロセスで再実行する。"""
    torch.set_num_threads(t)
    if BLAS_ENV:
        assert os.environ.get(BLAS_ENV) == str(t), (BLAS_ENV, t, os.environ.get(BLAS_ENV))


def best(f, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts)


@torch.inference_mode()
def ceilings(threads):
    rows = []
    a = torch.rand(2**28)  # 1 GiB fp32（L2 4 MiB を大きく超える）
    b = torch.empty_like(a)
    x, y = torch.rand(4096, 4096), torch.rand(4096, 4096)
    w, v = torch.rand(16 * cm.DFF, D), torch.rand(1, D)  # 1行GEMV、436 MB（L2+SLC を超え DRAM 律速にする）
    for t in threads:
        set_threads(t)
        rows.append({
            "threads": t,
            "read_gbs": a.numel() * 4 / best(a.sum) / 1e9,
            "copy_gbs": 2 * a.numel() * 4 / best(lambda: b.copy_(a)) / 1e9,
            "gemm4096_gflops": 2 * 4096**3 / best(lambda: x @ y) / 1e9,
            "gemv_gbs": w.numel() * 4 / best(lambda: F.linear(v, w), 50) / 1e9,
        })
        print(rows[-1])
    write(OUT / f"ceilings_cpu{TAG}.csv", rows)


@torch.inference_mode()
def rows_sweep(threads):
    """decode の GEMM 形状（行数 = batch × 並列チャンク × prefix）で、重み 436 MB を読む実効帯域を測る。"""
    w = torch.rand(16 * cm.DFF, D)
    out = []
    for t in threads:
        set_threads(t)
        for r in (1, 2, 4, 8, 16):
            x = torch.rand(r, D)
            s = best(lambda: F.linear(x, w), 20)
            out.append({"threads": t, "rows": r, "gbs": w.numel() * 4 / s / 1e9,
                        "gflops": 2 * r * w.numel() / s / 1e9})
            print(out[-1])
    write(OUT / f"rows_cpu{TAG}.csv", out)


def attn_variants(kv_heads):
    """decode（新規1位置、マスクなし）の attention。q: (b, h, 1, hd)、k/v: (b, kv, ctx, hd)。"""
    v = {"sdpa": lambda q, k, v: F.scaled_dot_product_attention(q, k, v, enable_gqa=kv_heads != q.shape[1])}
    if kv_heads != cm.VANILLA["MHA"].n_kv_heads:
        g = cm.VANILLA["MHA"].n_kv_heads // kv_heads
        # 同じ KV を共有する g 個のクエリヘッドを「長さ g のクエリ列」として1回の SDPA に渡す（KV を展開しない）
        v["grouped"] = lambda q, k, v: F.scaled_dot_product_attention(
            q.reshape(q.shape[0], kv_heads, g, -1), k, v).reshape(q.shape)
        v["repeat"] = lambda q, k, v: F.scaled_dot_product_attention(
            q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1))
    return v


@torch.inference_mode()
def attn_sweep(threads):
    """GQA の KV 読み出しの確認。16層分の KV を順に読む decode attention の時間と、KV bytes から見た実効帯域。"""
    out = []
    h, hd, L = cm.VANILLA["MHA"].n_kv_heads, cm.VANILLA["MHA"].head_dim, cm.VANILLA["MHA"].n_layers
    for t in threads:
        set_threads(t)
        for kvh in (h, cm.VANILLA["GQA8"].n_kv_heads):
            for b in (1, 4):
                for ctx in (128, 512, 2048, 4224):
                    q = torch.rand(b, h, 1, hd)
                    kvs = [(torch.rand(b, kvh, ctx, hd), torch.rand(b, kvh, ctx, hd)) for _ in range(L)]
                    fs = attn_variants(kvh)
                    ref = fs["sdpa"](q, *kvs[0])
                    for name, f in fs.items():
                        assert torch.allclose(f(q, *kvs[0]), ref, atol=1e-5), name
                        s = best(lambda: [f(q, k, v) for k, v in kvs], 10)
                        nbytes = L * 2 * b * kvh * ctx * hd * 4
                        out.append({"threads": t, "kv_heads": kvh, "batch": b, "ctx": ctx, "impl": name,
                                    "ms": 1e3 * s, "kv_mb": nbytes / 1e6, "kv_gbs": nbytes / s / 1e9})
                        print(out[-1])
                    del kvs
    write(OUT / f"attn_cpu{TAG}.csv", out)


@torch.inference_mode()
def tiles_sweep(threads):
    """packing 仮説の検証。重み 436 MB を出力次元方向に tile 行ずつ分け、タイルごとに F.linear を呼ぶ。
    GEMM が B を毎回 pack して DRAM 往復を増やしているなら、L2（M3 P クラスタ 16 MB）に収まるタイルで
    r>=2 の帯域が r=1 に近づくはず。tile=全行（65536）は rows_sweep と同条件の対照。"""
    w = torch.rand(16 * cm.DFF, D)
    out = []
    for t in threads:
        set_threads(t)
        for tile in (256, 1024, 4096, 16384, w.shape[0]):  # 1.7 / 6.8 / 27 / 109 / 436 MB
            ws = list(w.split(tile))  # 行スライスは連続メモリのビュー（コピーなし）
            for r in (1, 2, 4, 8, 16):
                x = torch.rand(r, D)
                s = best(lambda: [F.linear(x, wi) for wi in ws], 20)
                out.append({"threads": t, "tile_rows": tile, "tile_mb": tile * D * 4 / 1e6, "rows": r,
                            "gbs": w.numel() * 4 / s / 1e9})
                print(out[-1])
    write(OUT / f"tiles_cpu{TAG}.csv", out)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        if new:
            w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def bench(args):
    dtype = getattr(torch, args.dtype)
    cm.BYTES = torch.empty(0, dtype=dtype).element_size()  # 予測を計測と同じ精度で出す
    if args.prompts:  # 系列長スイープ: 生成長を固定してプロンプト長だけ変える
        regimes = {f"P{p}G{args.gen}": (p, args.gen) for p in args.prompts}
    else:
        regimes = {k: v for k, v in {"PF": (2048, 128), "DE": (128, 2048)}.items() if k in args.regimes}
    for t in args.threads:
        set_threads(t)
        for name in args.models:
            torch.manual_seed(0)
            m = MODELS[name]().to(dtype).eval()
            kw = {} if name.startswith("vanilla") else {"recgen": name == "photon_rec"}
            m.generate(torch.randint(V, (1, 64)), 64, dtype, **kw)  # ウォームアップ
            for rep in range(args.reps):
                for reg, (p, n) in regimes.items():
                    for b in args.batches:
                        time.sleep(args.cooldown)  # ファンレス機の熱スロットリング対策
                        pt, dt = m.generate(torch.randint(V, (b, p)), n, dtype, **kw)
                        pf, dec, _ = predicted(name, p, n, b)
                        ntok = b * (n - 1 if name.startswith("vanilla") else n)
                        row = {
                            "time": datetime.now().isoformat(timespec="seconds"),
                            "model": name, "regime": reg, "batch": b, "threads": t,
                            "dtype": args.dtype, "rep": rep,
                            "prefill_s": pt, "decode_s": dt, "ms_per_tok": 1e3 * dt / ntok,
                            "prefill_gflops_eff": pf[0] / pt / 1e9,
                            "dec_bw_eff_gbs": (dec[1] + dec[2]) / dt / 1e9,
                            "dec_gflops_eff": dec[0] / dt / 1e9,
                        }
                        print(row)
                        write(OUT / f"bench_cpu{TAG}.csv", [row])
            del m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ceilings", action="store_true")
    ap.add_argument("--rows", action="store_true")
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--attn", action="store_true")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--regimes", nargs="+", default=["PF", "DE"])
    ap.add_argument("--prompts", nargs="+", type=int, help="系列長スイープ（regime 名は P{prompt}G{gen}）")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--threads", nargs="+", type=int, default=[4])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=30.0)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = ap.parse_args()

    if BLAS_ENV and not args.check and [os.environ.get(BLAS_ENV)] != [str(t) for t in args.threads]:
        i = sys.argv.index("--threads") if "--threads" in sys.argv else len(sys.argv)
        j = i + 1
        while j < len(sys.argv) and sys.argv[j].isdigit():
            j += 1
        rest = sys.argv[1:i] + sys.argv[j:]
        for t in args.threads:
            subprocess.run([sys.executable, __file__, *rest, "--threads", str(t)], check=True,
                           env={**os.environ, BLAS_ENV: str(t)})
        return

    env = {"torch": torch.__version__, "platform": platform.platform(),
           "processor": platform.processor(), "flush_denormal": torch.set_flush_denormal(True),
           "config": torch.__config__.show(),
           "blas": BLAS, "blas_threads_env": BLAS_ENV and os.environ.get(BLAS_ENV)}
    if args.check:  # 検査は計測ではないので実行環境の記録を上書きしない
        check()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"env_cpu{TAG}.json").write_text(json.dumps(env, indent=1))
    if args.ceilings:
        ceilings(args.threads)
    elif args.rows:
        rows_sweep(args.threads)
    elif args.tiles:
        tiles_sweep(args.threads)
    elif args.attn:
        attn_sweep(args.threads)
    else:
        bench(args)


if __name__ == "__main__":
    main()
