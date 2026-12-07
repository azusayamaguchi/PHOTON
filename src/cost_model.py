"""層1: Vanilla Transformer と PHOTON (HierGen / RecGen) の推論コスト解析モデル。

1ステップ（重みを1回読む単位）ごとに FLOPs・重み読み出しbytes・KV読み出しbytes を数え、
prefill と decode 全体で合計する。構成は Ichikawa et al. (PHOTON) の表4・表10（600M）。

shortcut: 活性値・norm・softmax・embedding gather のbytes/FLOPsは無視。d≥1664では誤差は小さいが、
          小モデルや長いR+Cでは過小評価になる。層2の実測と乖離したらここを足す。
"""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

BYTES = 2  # bf16
ROWS = None  # dict を入れると decode の重みbytes を GEMM 行数ごとに集計する（形状を考慮した予測用）


def _by_rows(rows, nbytes):
    if ROWS is not None:
        ROWS[rows] = ROWS.get(rows, 0) + nbytes


@dataclass(frozen=True)
class Stack:
    """LLaMA型デコーダ層の積み重ね（SwiGLU、bias無し）。"""
    n_layers: int
    d: int
    d_ff: int
    n_kv_heads: int
    head_dim: int

    @property
    def kv_dim(self):
        return self.n_kv_heads * self.head_dim

    @property
    def layer_params(self):  # q,o: d×d / k,v: d×kv_dim / SwiGLU: 3·d·d_ff
        return 2 * self.d * self.d + 2 * self.d * self.kv_dim + 3 * self.d * self.d_ff

    def step(self, rows, ctx):
        """rows本のクエリを1回のGEMMで処理。各クエリは長さctxのKVを読む。"""
        L = self.n_layers
        flops = L * (2 * rows * self.layer_params + 4 * rows * ctx * self.d)  # QK^T と AV
        _by_rows(rows, L * self.layer_params * BYTES)
        return flops, L * self.layer_params * BYTES, L * rows * ctx * 2 * self.kv_dim * BYTES

    def prefill(self, n, batch):
        """n位置の因果prefill。KVは書き込みとして数える。"""
        L = self.n_layers
        flops = batch * L * (2 * n * self.layer_params + 4 * self.d * n * (n + 1) / 2)
        return flops, L * self.layer_params * BYTES, batch * L * n * 2 * self.kv_dim * BYTES

    def kv_size(self, n):
        return self.n_layers * n * 2 * self.kv_dim * BYTES


def linear(rows, d_in, d_out):
    _by_rows(rows, d_in * d_out * BYTES)
    return 2 * rows * d_in * d_out, d_in * d_out * BYTES, 0


def add(acc, x):
    return tuple(a + b for a, b in zip(acc, x))


D, DFF, V = 1664, 4096, 32000
VANILLA = {"MHA": Stack(16, D, DFF, 32, 52), "GQA8": Stack(16, D, DFF, 8, 52)}
PH = Stack(4, D, DFF, 32, 52)   # Enc1, Enc2, Dec2, Dec1 は同形
C1 = C2 = 4
R = 2                            # 論文に数値なし。Converterのパラメータ数 = 2.00·d² からの推定
B = C1 * C2                      # メタコンテキスト長


def vanilla(stack, prompt, gen, batch):
    pf = add(stack.prefill(prompt, batch), linear(batch, D, V))
    if ROWS is not None:
        ROWS.clear()  # prefill 分を除き decode だけを残す
    dec = (0, 0, 0)
    for t in range(prompt + 1, prompt + gen):  # 最初の1トークンはprefillのLM headで出る
        dec = add(dec, stack.step(batch, t))
        dec = add(dec, linear(batch, D, V))
    return pf, dec, stack.kv_size(prompt + gen) * batch


def photon(prompt, gen, batch, recgen):
    assert prompt % B == 0 and gen % B == 0
    m1, m2 = prompt // C1, prompt // B
    pf = add(PH.prefill(m1, batch), linear(batch * m2, C2 * D, D))  # Enc1 → chunker2
    pf = add(pf, PH.prefill(m2, batch))                              # Enc2
    if ROWS is not None:
        ROWS.clear()  # prefill 分を除き decode だけを残す
    dec = (0, 0, 0)
    for g in range(gen // B):
        t = prompt + g * B  # この時点で確定しているトークン数
        # top-down: converter → Dec2 (prefix R + C2-1 step) → converter → Dec1 (C2チャンク並列)
        dec = add(dec, linear(batch, D, R * D))
        for j in range(C2):
            dec = add(dec, PH.step(batch * (R if j == 0 else 1), R + j))
        dec = add(dec, linear(batch * C2, D, R * D))
        for j in range(C1):
            dec = add(dec, PH.step(batch * C2 * (R if j == 0 else 1), R + j))
            dec = add(dec, linear(batch * C2, D, V))
        if g == gen // B - 1:
            break  # 最後のメタコンテキスト後の大域更新は不要
        if not recgen:  # HierGen: 生成16トークンをEnc1で再エンコード（4位置を1GEMM）
            dec = add(dec, PH.step(batch * C2, (t + B) // C1))
        dec = add(dec, linear(batch, C2 * D, D))          # chunker2（RecGenは再構成から）
        dec = add(dec, PH.step(batch, (t + B) // B))      # Enc2 1ステップ
    T = prompt + gen
    kv = PH.kv_size(T // B) + (0 if recgen else PH.kv_size(T // C1))
    return pf, dec, kv * batch


def self_check():
    # decode の行数別重みbytes の合計 = decode 重みbytes
    global ROWS
    for f in (lambda: vanilla(VANILLA["MHA"], 64, 32, 4), lambda: photon(64, 32, 4, False)):
        ROWS = {}
        _, dec, _ = f()
        assert sum(ROWS.values()) == dec[1], (ROWS, dec)
    ROWS = None
    # 表4: Vanilla 600M Transformer Blocks = 504,418,304（norm分のずれのみ許容）
    assert abs(16 * VANILLA["MHA"].layer_params - 504_418_304) / 504_418_304 < 1e-3
    # 表10: Ctx Encoder (4層) = 126,106,240
    assert abs(PH.n_layers * PH.layer_params - 126_106_240) / 126_106_240 < 1e-3
    # 表10: Converter 5,541,120 ≈ R·d²
    assert abs(R * D * D - 5_541_120) / 5_541_120 < 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data/results/cost_model.csv"))
    args = ap.parse_args()
    self_check()

    regimes = {"PF": (2048, 128), "DE": (128, 2048)}
    rows = []
    for reg, (p, n) in regimes.items():
        for bs in [1, 4, 16, 64, 256]:
            models = {f"vanilla_{k}": vanilla(s, p, n, bs) for k, s in VANILLA.items()}
            models["photon_hier"] = photon(p, n, bs, recgen=False)
            models["photon_rec"] = photon(p, n, bs, recgen=True)
            for name, (pf, dec, kv) in models.items():
                tok = bs * (n - 1) if name.startswith("vanilla") else bs * n
                rows.append({
                    "regime": reg, "batch": bs, "model": name,
                    "prefill_gflop": pf[0] / 1e9,
                    "prefill_weight_mb": pf[1] / 1e6, "prefill_kv_write_mb": pf[2] / 1e6,
                    "dec_mflop_per_tok": dec[0] / tok / 1e6,
                    "dec_weight_mb_per_tok": dec[1] / tok / 1e6,
                    "dec_kv_mb_per_tok": dec[2] / tok / 1e6,
                    "dec_intensity_flop_per_byte": dec[0] / (dec[1] + dec[2]),
                    "kv_final_gib_per_sample": kv / bs / 2**30,
                })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
