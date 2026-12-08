# PHOTON 研究 引き継ぎ（2026-12-07）

## 研究の目的

階層型自己回帰LLM「PHOTON」（Ichikawa et al., Fujitsu）の推論コストを、同じバックエンドで実装した Transformer と比べて評価する。主に CPU 上で評価する。課題は「階層型アーキテクチャはLLM推論のGPU依存をどこまで減らせるか」である。

評価は3層に分ける。

| 層 | 内容 | 計算資源 | 状態 |
|---|---|---|---|
| 1 | 解析モデル：FLOPs、重みbytes、KV bytes を batch と系列長の関数として求める | 不要 | 完了 |
| 2 | ランダム重みで実測し、層1と照合する | Mac M3 CPU → Eddie / Dawn | スクリプト作成済み、未実行 |
| 3 | 品質の代理指標：10M〜100M規模で学習し、PPL と長文脈タスク（passkey など）を評価する | Mac〜Eddie A100 | 未着手 |

主張できる範囲は次のとおりとする。
- 層1と層2だけで言えるのは「この構成でのCPU推論のコスト構造」までである。
- 「GPUなしで実用的なLLM推論ができる」と言うには層3が必要になる。

## ファイル構成

結果のまとめは `results_layer2.md` にある。

```
PHOTON/
├── HANDOFF.md            # 本ファイル
├── decision_log.md       # 前提と判断の記録（更新を続ける）
├── src/
│   ├── cost_model.py     # 層1。単独で実行でき、torch は不要
│   ├── bench_cpu.py      # 層2。cost_model を import する。torch 2.5 以上が必要
│   ├── summarize.py      # 層2の集計。中央値、予測比、上限比、形状考慮の予測を出す（pandas）
│   ├── roofline.py       # 図3：Roofline
│   └── figures.py        # 図1、2、4〜7（解析値、速度比、ms/token、予測誤差、BW_eff(r)）
└── data/results/         # 出力先。必ずルート直下に置き、src/ の下には置かない
    ├── cost_model.csv    # 層1の出力（bf16、600M）
    ├── ceilings_cpu.csv  # --ceilings の出力（未生成）
    ├── bench_cpu.csv     # 本計測の出力（未生成。実行のたびに追記）
    └── env_cpu.json      # 実行環境の記録
```

## 論文の要点（研究設計に効く点）

- 構成（600M、表10）：L=2、C1=C2=4（メタコンテキストは16トークン）。d=1664、MHA（32 heads、head_dim 52）。Enc1、Enc2、Dec2、Dec1 はそれぞれ4層で、ファイル上の Vanilla は16層。
- 計算経路は入力に依存しない。chunker は固定長の連結（l=1）または線形写像（l=2）で、局所デコーダの attention 範囲は R+C で固定である。したがってランダム重みで性能を測ってよい。学習済み重みでの確認は後で行う。
- R（Converter の出力ベクトル数）は論文に数値がない。パラメータ数が 2.00·d² になることから R=2 と推定した。未確認である。
- 論文の弱点
  - 「10³倍」は TPM＝throughput/memory という比率指標によるもので、改善幅はスループットの倍率とメモリの倍率の積になる。
  - Vanilla は MHA で、GQA のベースラインがない。
  - 品質は teacher forcing（HierGen）で評価されており、RecGen の品質は測られていない。
  - 長文脈タスクがなく、学習時の文脈長は2048である。
  - 600M で PPL が 22.4 から 29.9 に悪化する。
- 論文の「Memory」は KV の式から再現できない。Vanilla の PF と DE は系列長の合計が同じなのに 0.275 と 0.230 で値が異なる。何を含むのか定義が書かれていない。

## 層1の結果（600M、bf16）と層2で検証する予測

| | Vanilla MHA | Vanilla GQA8 | HierGen | RecGen |
|---|---|---|---|---|
| prefill FLOPs（PF、B=1） | 2,289 GFLOP | 2,017 | 168 | 168 |
| decode 重みbytes/token（B=1） | 1,115 MB | 982 | 183 | 169 |
| decode KV bytes/token（PF） | 225 MB | 56 | 3.4 | 0.33 |
| 演算強度（B=1） | 1.0 FLOP/B | 1.2 | 3.1 | 3.1 |

予測（層2で確かめる）
1. batch 1 の CPU では decode は約7〜8倍速くなる。速度はメモリ帯域で決まり、差の主因は重みの読み出しにある。Dec1 が4チャンクをまとめて処理し、読んだ重みを4トークンで使い回すためである。KV 削減の寄与は小さい。
2. prefill は約13.6倍速くなる。PHOTON の prefill は Enc1 と Enc2 だけで済み、演算で速度が決まるため FLOPs 比がそのまま速度比になる。
3. KV 削減が効くのは batch が大きいときである。B=256 では bytes/token の差が約230倍になる。
4. RecGen と HierGen の差は B=1 では小さい（重みbytes で約8%）。

## 計測環境（Mac）

- MacBook Air M3（P4＋E4）、メモリ16 GB、ファンなし。
- PyTorch 2.11.0（conda）。BLAS は OpenBLAS で、MKLDNN はない。CPU capability は DEFAULT。既定のスレッド数は4。
- 既定の精度は fp32 とする。bf16 の CPU 行列積が速い経路を使えるかは未確認なので、`--dtype bfloat16` で別に比べる。
- 熱対策として各計測の前に30秒待つ。電源に接続し、低電力モードは切っておく。
- 上限値は公称値を使わず、`--ceilings` で実測した値を使う。

## 次にやること（順番どおり）

1〜3. 完了（Mac）。`--check` は通過、ceilings を1回計測、`--reps 1 --batches 1` で試行実行した。その後 attention マスクと GEMV ceiling を修正した（decision_log 参照）。試行実行の bench_cpu.csv は修正前のコードによるものなので本集計に使わない。
   - スレッド制御を確認済み。torch.set_num_threads は OpenBLAS に効かなかったため set_threads() で修正した（decision_log 参照）。修正前の ceilings_cpu.csv と bench_cpu.csv は破棄して再計測する。
4〜5. 完了（Mac、fp32、threads=4、reps=3、B=1,4）。結果は data/results/summary_cpu.csv にある。判定は暫定で、B は4までしか測っていない。
   - 予測2（prefill が約13.6倍）：支持された。PF は B=1 で 12.8〜13.0倍、B=4 で 15.1倍だった。GEMM 上限に対しては 74〜82%。DE（prompt 128）は 4〜9倍で、短い系列では演算律速にならない。
   - 予測1（B=1 の decode が7〜8倍）：棄却された。実測は 3.3〜4.1倍だった。Vanilla は DRAM 上限の 78〜79%（63 GB/s）に達するが、PHOTON は 39〜41%（32 GB/s）にとどまる。PHOTON の decode は帯域律速になっていない。
   - 予測3（KV 削減は batch を増やすと効く）：方向は合っている。速度比は B=1 の 3.3〜4.1倍から B=4 の 6.2〜7.4倍に上がった。ただし B=4 では Vanilla も DRAM 上限の 30〜40% に落ちる。
   - 予測4（B=1 で RecGen と HierGen の差は小さい）：おおむね合っている。Rec は Hier より 1.13〜1.16倍速く、予測は 1.08〜1.10倍だった。
   - GQA8 の MHA に対する速度比は、予測の 1.22〜1.67倍に対して実測 1.12〜1.16倍だった。KV 削減分が速度に表れていない。
   - 結果：GEMV から細長い GEMM（r≥2）に移ると実効帯域が r=1 の約45%に下がる。OpenBLAS と Accelerate（Mac）、MKL（Linux、参考値）のすべてで観測した。PHOTON は B=1 でも Dec1 が4行、prefix が2行の細長い GEMM になる。packing による DRAM 往復の増加を原因とする仮説は、事前に決めた基準で棄却した（decision_log 参照）。
5'. rows スイープ（`python src/bench_cpu.py --rows --threads 1 2 4`）と Roofline 図（`python src/summarize.py && python src/roofline.py`、出力は data/results/roofline_cpu.png）を Mac で実行した。r=1 では 74 GB/s だが、r≥2 では 25〜31 GB/s に下がる。PHOTON の B=1 decode（32 GB/s）は r=2〜4 の値と一致した。
6'. 結論（2026-12-07 確定）：行列の形状に依存しない単一の Roofline（DRAM 帯域 × 演算強度）では、PHOTON の decode 性能を予測できない。細長い GEMM で性能が下がる原因の解明（BLAS 内部の調査）はここで打ち切る。研究の主題から外れるためである。
7'. 形状を考慮した予測（完了）：PHOTON の decode 速度比の予測は、通常の Roofline では 6.6〜11.8倍、形状考慮では 3.5〜7.5倍になった。実測は 3.3〜7.4倍である（decision_log 参照）。
8'. 系列長スイープ（完了、結果は decision_log 参照）：prompt を 128 から 4096 に伸ばすと、vanilla_MHA に対する速度比は decode（B=1）で 3.0〜3.3 から 4.4〜4.8 に、prefill と decode を合わせた合計（B=1）で 3.1〜3.4 から 9.7〜10.2 に上がった。GQA8 の結果は SDPA の実装が原因で異常と推定し、保留している。コマンド：`python src/bench_cpu.py --reps 3 --batches 1 4 --prompts 128 512 2048 4096 --gen 128` を実行し、続けて `python src/summarize.py` を実行する。
9'. (e) GQA（完了）：decode を grouped 実装に変えて再計測した。GQA8 に対する PHOTON の速度比（B=1、prompt 128 から 4096）は、decode で 2.7〜2.9 から 3.5〜3.8 に、合計で 2.7〜3.0 から 8.6〜9.1 に上がった（decision_log 参照）。
10'. 図（実装済み、Mac で未出力）：`python src/summarize.py && python src/roofline.py && python src/figures.py` で、data/results/roofline_cpu.png と fig1〜2、fig4〜7 を出力する。
11'. 以降の候補（提案、未決定）：(b) `--dtype bfloat16` で計測する。(c) Eddie/Dawn で計測する。(d) 層3の設計。
6. Roofline 図を描く。上限は実測値を使う。
7. 以降の候補（未決定）
   - 学習済み重みとランダム重みで計測値が一致するかの検証
   - Eddie A100 と Dawn Max 1550 での計測
   - 900M と 1.2B 構成の追加
   - 層3の設計

## 作業上の約束

- 研究用のスクリプトは `src/` に、データは `data/` に置く。`data/` はプロジェクトのルート直下で、`src/` の下には置かない。
- 並列化できるところは並列化する。ただしベンチマークの計測は意図的に直列にしている。並列に走らせると帯域を奪い合い、計測が汚れるためである。
- 結果について「変えていない」（触っていない）と「変化なし」（再実行して比べ、同じだった）を区別する。後者は何を比べたかを明記する。
- 前提を置いたり変えたりしたときは `decision_log.md` に追記する。
- 次にやることの案は提案として出し、計画に決定事項として書き込まない。

## 省略していること（cost_model.py と bench_cpu.py 共通）

- 活性値、norm、softmax、embedding の gather、RoPE にかかる bytes と FLOPs は数えていない。bench_cpu.py では RoPE を実装していない。層3では必要になる。
- ピークメモリ（RSS）は計測していない。KV のサイズは解析値を使っている。
