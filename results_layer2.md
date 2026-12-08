# PHOTON の CPU 推論コスト：解析モデル（層1）と実測（層2）の結果

2026-12-08 時点。判断の経緯は `decision_log.md`、作業の状態は `HANDOFF.md` に記録している。

## 1. 目的と主張の範囲

階層型自己回帰 LM の PHOTON [1] について、推論コストを同じ実装基盤の Transformer（Vanilla）と比べ、CPU 上で評価する。研究上の問いは「階層型アーキテクチャは LLM 推論の GPU 依存をどこまで減らせるか」である。

- 層1は解析モデルである。FLOPs、重みの読み出し bytes、KV の読み出し bytes を、batch と系列長の関数として求める。
- 層2はランダム重みでの実測である。PHOTON の計算経路は入力に依存しない（chunker は固定長、局所デコーダの attention 範囲は R+C で固定）ため、速度の計測はランダム重みで行ってよい。
- 主張の範囲は「この構成での CPU 推論のコスト構造」である。品質（PPL、長文脈タスク）は層3の課題で、本書では扱わない。「GPU なしで実用的な LLM 推論ができる」という主張は、本書の結果からは導けない。

## 2. 対象と方法

### 2.1 モデル構成（600M）

| 項目 | Vanilla | PHOTON |
|---|---|---|
| 構成の出典 | [1] 表4 | [1] 表10 |
| d / heads / head_dim / d_ff | 1664 / 32 / 52 / 4096 | 同左 |
| 層数 | 16 | Enc1、Enc2、Dec2、Dec1 がそれぞれ4層 |
| 階層 | なし | L=2、C1=C2=4（メタコンテキストは16トークン） |
| KV head | MHA は 32、GQA8 は 8（GQA8 は [1] にない比較対象として追加） | 32 |

- PHOTON の生成方式は2つである。HierGen は生成したトークンを Enc1 で再エンコードし、RecGen は再構成した潜在表現から最上位の文脈を更新する。
- Converter の出力ベクトル数 R は [1] に数値がない。パラメータ数が 2.00·d² になることから R=2 と推定した（未確認）。
- パラメータ数が [1] の表と相対誤差 0.1% 未満で一致することを、自己検査（`--check`）で確かめた。

### 2.2 計測環境

| 項目 | 値 |
|---|---|
| 機械 | MacBook Air M3（P コア4＋E コア4）、メモリ 16 GB、ファンなし |
| ソフトウェア | PyTorch 2.11.0 [2]（conda）、BLAS は OpenBLAS [3] |
| 条件 | fp32、threads=4、各計測の前に30秒待機、reps=3 の中央値 |
| 上限値（実測） | DRAM 帯域 BW_dram = max(read, GEMV) = 80.2 GB/s、GEMM（4096²）= 417 GFLOP/s |

- 上限値には公称値ではなく、`--ceilings` で実測した値を使った。
- OpenBLAS のスレッド数は `torch.set_num_threads` では変わらない。そこで `OPENBLAS_NUM_THREADS` を付けて、スレッド数ごとに別プロセスで計測した。GEMM の上限は 1/2/4 スレッドで 115 / 224 / 417 GFLOP/s で、スレッド数にほぼ比例した。
- 比較のため Accelerate [4] でも計測した（2.4、4.3 節）。

### 2.3 計測条件

- PF/DE：prompt 2048 と gen 128、prompt 128 と gen 2048 の2条件、B=1 と 4。
- 系列長スイープ：gen を 128 に固定し、prompt = 128、512、2048、4096、B=1 と 4。
- 再現性：P2048G128 と PF は同じ条件である。時刻を変えた2回の計測の差は 5% 以内だった。

### 2.4 実装上の注意（計測値に影響した点）

1. **prefill の attention:** 明示的な bool マスクを使うと、CPU では遅い実装が選ばれる。最初の位置から始まる計算は `is_causal=True` に置き換えた（数値は同じ）。
2. **GQA の decode:** `enable_gqa=True` の経路では、KV の実効帯域が MHA の約半分にとどまった。ctx≥2048 では、KV を展開しない書き方より 31〜43% 遅かった。decode は、g 個のクエリヘッドを長さ g のクエリ列として1回の SDPA に渡す書き方に変えた（2.1 節の自己検査で一致を確認）。本書の GQA8 の数値はすべて変更後のものである。
3. **省略した項:** 活性値、norm、softmax、embedding の gather、RoPE（bench には RoPE を実装していない）。

## 3. 結果

### 3.1 系列長に対する速度比（gen=128）

vanilla_MHA に対する速度比（prompt = 128 / 512 / 2048 / 4096）を下に示す。

| 指標 | B | HierGen | RecGen | GQA8 |
|---|---|---|---|---|
| prefill | 1 | 5.2 / 9.9 / 13.9 / 17.1 | 4.5 / 9.6 / 13.6 / 17.1 | 1.18 / 1.16 / 1.14 / 1.08 |
| prefill | 4 | 8.5 / 13.9 / 15.0 / 19.6 | 8.5 / 14.1 / 15.2 / 19.7 | 1.14 / 1.13 / 1.08 / 1.09 |
| decode | 1 | 3.0 / 3.2 / 3.8 / 4.4 | 3.3 / 3.6 / 4.2 / 4.8 | 1.13 / 1.14 / 1.20 / 1.26 |
| decode | 4 | 4.8 / 6.0 / 6.3 / 8.8 | 5.4 / 6.5 / 7.1 / 9.7 | 1.21 / 1.18 / 1.15 / 1.28 |

GQA8 に対する PHOTON の速度比を下に示す。GQA8 のほうが MHA より強い比較対象である。

| 指標 | B | HierGen | RecGen |
|---|---|---|---|
| decode | 1 | 2.7 / 2.8 / 3.2 / 3.5 | 2.9 / 3.2 / 3.5 / 3.8 |
| decode | 4 | 4.0 / 5.1 / 5.5 / 6.9 | 4.5 / 5.5 / 6.2 / 7.6 |
| 合計（prefill＋128トークン） | 1 | 2.7 / 3.4 / 5.6 / 8.6 | 3.0 / 3.8 / 6.0 / 9.1 |
| 合計（prefill＋128トークン） | 4 | 4.2 / 6.4 / 9.2 / 13.8 | 4.7 / 6.8 / 9.9 / 14.3 |

観測：

- decode の ms/token は、PHOTON ではプロンプト長によらずほぼ一定だった（B=1 で HierGen 11.1〜11.8、RecGen 10.1〜10.7）。Vanilla MHA は 35.5 から 49.3、GQA8 は 31.5 から 39.2 に増えた。decode の速度比がプロンプト長とともに大きくなるのは、Vanilla 側の KV 読み出しが増えるためである（図5）。
- RecGen は HierGen より decode が 1.08〜1.14倍速い（系列長スイープ。PF/DE を含めると 1.08〜1.19倍）。
- prefill の速度比は、短いプロンプトで FLOPs 比の予測を下回り（prompt 128、B=1 で 5.2 対 12.7）、長いプロンプトで上回った（prompt 4096 で 17.1 対 14.6）。
  - 短い側：PHOTON の Enc1 は 32 位置しかなく、GEMM 上限に対する比が 0.26〜0.29 と低い。
  - 長い側：Vanilla の GEMM 上限に対する比が 0.69 に下がる。O(n²) の attention の割合が増えることによると推論しているが、検証していない。

### 3.2 KV 容量（解析値、fp32、prompt 4096＋gen 128）

| B | Vanilla MHA | Vanilla GQA8 | HierGen | RecGen |
|---|---|---|---|---|
| 1 | 0.84 GiB | 0.21 GiB | 0.065 GiB | 0.013 GiB |
| 4 | 3.35 GiB | 0.84 GiB | 0.26 GiB | 0.05 GiB |

RecGen は prefill の後に最上位以外の大域キャッシュを捨てるので、MHA の 1/64、GQA8 の 1/16 になる。

## 4. 予測モデルの評価

### 4.1 通常の Roofline の破綻

層1の予測では、B=1 の decode が 7〜8倍速くなるはずだった（帯域で速度が決まり、主因は重みの読み出し量の削減）。実測は 3.3〜4.1倍だった（PF/DE 条件）。

- Vanilla の B=1 decode は DRAM 上限の 79%（63 GB/s）に達した。一方、PHOTON は 40%（32 GB/s）にとどまった。
- PHOTON は B=1 でも、行列積の行数 r が2〜8の細長い GEMM になる。Dec1 は4チャンクを並列に処理し、Converter の prefix は R=2 である。

### 4.2 細長い GEMM の実効帯域 BW_eff(r)

436 MB の重み（fp32）に対し、F.linear を行数 r で実行したときの実効帯域を下に示す（threads=4）。

| BLAS | r=1 | r=2 | r=4 | r=8 | r=16 |
|---|---|---|---|---|---|
| OpenBLAS | 74.2 | 31.4 | 31.3 | 30.7 | 24.6 |
| Accelerate | 68.1 | 31.0 | 31.5 | 31.0 | 29.4 |

単位は GB/s である。

- r≥2 では、帯域が r=1 の 33〜46% に下がった。OpenBLAS と Accelerate（Mac）の両方で同じ傾向だった。MKL（Linux、参考値）でも r=4 で 51 GB/s から 22 GB/s に下がった。
- 「B を packing することで DRAM の往復が増える」という仮説は、重みを L2 に収まる大きさのタイルに分けても r≥2 の帯域が回復しなかったので、事前に決めた基準で棄却した（回復は r=1 に対して最大 0.51、基準は 0.8）。
- 細長い GEMM が遅い原因はこれ以上調べない。研究の主題から外れるためである。

### 4.3 形状を考慮した予測

重み転送の時間を GEMM の行数ごとに分けて、次のように見積もる。

$$
t_{\mathrm{dec}} = \sum_r \frac{W_r}{BW_{\mathrm{eff}}(r)} + \frac{KV}{BW_{\mathrm{dram}}}
$$

- W_r は、層1のモデルで decode の重み bytes を行数 r ごとに集計した値である。
- BW_eff(r) は 4.2 節の OpenBLAS の値をそのまま使い、PHOTON の実測に合わせた調整はしていない。r>16 では r=16 の値を使う。
- 通常の Roofline は、すべての重みと KV を BW_dram で割る：t = (W + KV) / BW_dram。

vanilla_MHA に対する decode 速度比の予測誤差（予測/実測 − 1、全条件）を下に示す。

| 対象 | 通常の Roofline | 形状考慮 |
|---|---|---|
| PHOTON（HierGen、RecGen） | +21〜+106% | −10〜+13% |
| GQA8 | ― | −4〜+22% |

decode の絶対時間の予測誤差（全条件）を下に示す。

| 対象 | B | 通常の Roofline | 形状考慮 |
|---|---|---|---|
| PHOTON | 1 | −61〜−58% | −21〜−15% |
| PHOTON | 4 | −77〜−72% | −34〜−18% |
| Vanilla MHA | 1 | −22〜−20% | −17〜−14% |
| Vanilla MHA | 4 | −70〜−57% | −36〜−20% |
| Vanilla GQA8 | 1 | −30〜−22% | −25〜−16% |
| Vanilla GQA8 | 4 | −74〜−67% | −43〜−16% |

結論：

- 行列の形状に依存しない単一の Roofline では、PHOTON の decode 速度比が最大で約2倍に過大評価される。
- 独立に測った形状別の実効帯域を使えば、PHOTON の速度比は ±13% 以内で実測と一致した。
- 絶対時間は、形状を考慮しても全条件で過小評価のまま残った。層1で無視した項（活性値、norm、softmax、カーネル呼び出しのオーバーヘッド）と、KV 読み出しの実効帯域（GQA の attention は最大約 54 GB/s）が考えられる。比をとるとこの共通の偏りが打ち消し合うと推論している。いずれも未検証である。

## 5. 論文 [1] の主張との関係

- [1] の「10³倍」は TPM（throughput / memory）による値で、改善幅はスループットの倍率とメモリの倍率の積になる。本書の速度比はスループット側だけを測ったものである。
- [1] の比較対象は MHA だけである。本書では、GQA8 を基準にしても PHOTON の優位がプロンプト長とともに大きくなることを確かめた（B=1、prompt 4096 で、decode 3.5〜3.8倍、合計 8.6〜9.1倍）。
- [1] の品質評価は teacher forcing（HierGen）によるもので、RecGen の品質と長文脈タスクは評価されていない。本書の速度の結果は、品質が保たれることを前提にしない。

## 6. 未解決の点と次の候補（提案、未決定）

- 層3：10M〜100M 規模で学習し、PPL と長文脈タスク（passkey など）を評価する。GPU への依存を下げられるかを主張するには、これが必要である。
- `--dtype bfloat16` での計測。
- Eddie A100 と Dawn Max 1550 での計測。
- 学習済み重みとランダム重みで計測値が一致するかの確認。
- 900M と 1.2B 構成の追加。
- 未解決の観測：
  - GQA8 の ms/token の増分（+7.6 ms）が、attention 単体の計測から見込まれる増分（約 +4.0 ms）を上回る。
  - Accelerate で tile=1024 のとき帯域が 18.7 GB/s に落ちる。

## 7. 図とデータ

| 図 | ファイル | 内容 |
|---|---|---|
| 図1 | `data/results/fig1_flops.png` | prefill の GFLOP と decode の MFLOP/token × 系列長（解析値） |
| 図2 | `data/results/fig2_memory.png` | KV 容量と decode の MB/token × 系列長（解析値） |
| 図3 | `data/results/roofline_cpu.png` | Roofline（実測の上限値と BW_eff(r) の曲線） |
| 図4 | `data/results/fig4_speedup.png` | vanilla_MHA に対する速度比（実測と2種類の予測） |
| 図5 | `data/results/fig5_ms_per_tok.png` | decode の ms/token（実測と形状考慮の予測） |
| 図6 | `data/results/fig6_pred_error.png` | decode 時間の予測誤差 |
| 図7 | `data/results/fig7_bw_rows.png` | BW_eff(r) |

- 図1と図2の 4096 を超える部分は、解析値の外挿である。
- 図4と図5の帯は3回の最小〜最大で、信頼区間ではない。
- 集計値は `data/results/summary_cpu.csv`、microbenchmark の値は `rows_cpu.csv`、`tiles_cpu*.csv`、`attn_cpu.csv`、`ceilings_cpu*.csv` にある。

再現手順（プロジェクトのルートで実行する）：

```bash
python src/bench_cpu.py --check
python src/bench_cpu.py --ceilings --threads 1 2 4
python src/bench_cpu.py --rows --threads 1 2 4
python src/bench_cpu.py --reps 3 --batches 1 4
python src/bench_cpu.py --reps 3 --batches 1 4 --prompts 128 512 2048 4096 --gen 128
python src/summarize.py && python src/roofline.py && python src/figures.py
```

## まとめ

- PHOTON（600M）は Mac M3 CPU 上で、prompt 4096、gen 128 の条件において、vanilla_MHA に対して prefill が約17倍、decode が 4.4〜4.8倍（B=1）速かった。GQA8 に対しては、prefill と decode の合計で 8.6〜9.1倍（B=1）だった。
- 優位はプロンプト長とともに大きくなる。PHOTON の decode 時間は文脈長にほぼ依存しないためである。
- KV 容量は、prompt 4096 で MHA の 1/13（HierGen）から 1/64（RecGen）だった。
- B=1 の decode が予測の約半分にとどまった主因は、PHOTON が B=1 でも細長い GEMM になり、汎用 BLAS ではその実効帯域が GEMV の約45%に下がることである。行列形状を考慮した予測は、速度比を ±13% 以内で再現した。
- 品質は未評価であり、本書の結果は推論コストの構造に限られる。

## 出典

1. Ichikawa, Y., Takagi, N., Nakagawa, T., Kanazawa, Y., & Sakai, A. (2026). PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation. *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 38365–38383. https://aclanthology.org/2026.acl-long.1778/ （arXiv:2512.20687, https://doi.org/10.48550/arXiv.2512.20687）
2. Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems 32*. https://doi.org/10.48550/arXiv.1912.01703
3. OpenBLAS: An optimized BLAS library. https://github.com/OpenMathLib/OpenBLAS
4. Apple. Accelerate framework. https://developer.apple.com/documentation/accelerate
5. Williams, S., Waterman, A., & Patterson, D. (2009). Roofline: An Insightful Visual Performance Model for Multicore Architectures. *Communications of the ACM*, 52(4), 65–76. https://doi.org/10.1145/1498765.1498785
