# PHOTON 研究 判断記録

## 2026-12-07 層1 コストモデル（src/cost_model.py）

- 対象構成：論文 表4（Vanilla 600M）・表10（PHOTON 600M）。bf16、C1=C2=4、L=2。
- 比較相手に Vanilla GQA（KV head 8）を追加。論文の Vanilla は MHA（KV head 32）のみ。
- R（Converter の出力ベクトル数）は論文に数値がない。Converter のパラメータ数 5,541,120 が 2.00·d² に一致することから R=2 と推定。未確認。
- 計数の単位は「重みを1回読むステップ」。同一ステップ内の行（batch、Dec1 の並列チャンク、Converter の prefix R 位置）は1回の GEMM とみなす。
- 生成スケジュール：
  - Vanilla：prefill の LM head で1トークン目を出し、残り gen−1 トークンを1ステップずつ生成。
  - PHOTON：メタコンテキスト（16トークン）ごとに Converter→Dec2（prefix R + 3ステップ）→Converter→Dec1（4チャンク並列、prefix R + 3ステップ、LM head 4回）→ chunker2 → Enc2 1ステップ。HierGen は Enc2 の前に Enc1 で新規4位置を再エンコード。
  - PHOTON prefill は Enc1・Enc2 のみ（デコーダは走らせない）。
- 無視した項：活性値の読み書き、norm、softmax、embedding gather、RoPE。層2の実測と乖離した場合に追加する。
- パラメータ数の照合（層1）：Vanilla Transformer Blocks、PHOTON Ctx Encoder、Converter について論文の表と相対誤差 0.1% 未満（norm 分）であることを self_check() で確認。

## 2026-12-07 層2 CPU 実測（src/bench_cpu.py）

- 計測機：MacBook Air M3（P4+E4、16 GB）、PyTorch 2.11.0（conda、BLAS=OpenBLAS、MKLDNN 無し）。
- 精度は fp32 を既定とする。この build の CPU bf16 GEMM が高速経路を持つかは未確認のため、bf16 は --dtype で別途比較する。予測側も cm.BYTES を計測精度に合わせる。
- 生成スケジュールは cost_model.py と同一。重みはランダム（seed 0）、トークンは argmax、生成長は固定。photon_hier と photon_rec は同一重み。
- 熱：ファンレスのため各計測前に既定30秒の待機、反復ごとに全条件を一巡させる順序。生値を全て CSV に追記し、集計は中央値で行う。
- 並列実行はしない（同時実行は帯域を奪い合い計測を汚す）。
- 上限値（帯域・GEMM）は公称値ではなく --ceilings の実測値を使う。
- 省略：RoPE、ピークメモリ（RSS）の計測。KV サイズは解析値を使う。

## 2026-12-07 層2 修正（試行実行の後）

- attention：pos==0 かつ n>1（prefill、Converter の prefix R 位置）を明示 bool マスクから `is_causal=True` に変えた。数値は同じで、`--check` が通ることを確認した。Linux 4コアで (1,32,2048,52) の SDPA を測ると、マスクありは 0.174 s、is_causal は 0.076 s で、最大差は 0 だった。マスクありの経路は prefill を過小評価する。系列長が長い Vanilla のほうが不利になり、prefill の速度比（予測2）が過大に出る。修正前の bench_cpu.csv の行（Mac の試行実行）は本集計に使わない。
- ceilings の GEMV：行列を DFF×D（27 MB）から 16·DFF×D（436 MB）に大きくした。Mac の最初の計測では 1スレッドで 128.7 GB/s になり、read（64.7 GB/s）を上回った。27 MB だと M3 の L2 と SLC に一部が残るためと推定している（未確認）。decode では1トークンごとに 1.1 GB 以上の重みを読むので、キャッシュに載らない大きさに合わせた。
- 未解決（観測）：Mac の gemm4096 が threads=1/2/4 でほぼ同じ 505〜511 GFLOP/s だった。この値は P コア1個の NEON fp32 理論値（概算で約130 GFLOP/s）を超える。`torch.set_num_threads` が OpenBLAS のスレッド数を制御していない可能性がある（推論、未検証）。その場合 threads 列は BLAS の実スレッド数を表さない。
- 集計：src/summarize.py を追加した。条件ごとの中央値を取り、vanilla_MHA に対する実測の速度比を層1の予測比（decode は bytes/token 比、prefill は FLOPs 比）と並べる。あわせて ceilings に対する比も出す。出力は data/results/summary_cpu.csv。

## 2026-12-07 スレッド制御の確認と修正

- 観測（Mac、ceilings threads=1）：`OPENBLAS_NUM_THREADS=1` を付けると gemm4096 が 114.6 GFLOP/s、付けないと 472.5 GFLOP/s だった。前者は P コア1個の NEON fp32 理論値（約130 GFLOP/s）に近い。gemv_gbs も 61.2 GB/s と 91.0 GB/s で差があった。
- 結論：`torch.set_num_threads` は OpenBLAS のスレッド数を変えない。したがって修正前の ceilings と試行実行の threads 列は、BLAS が実際に使ったスレッド数を表していない。
- 修正：`set_threads()` を追加し、torch のスレッド数を設定すると同時に `openblas_set_num_threads` も呼ぶようにした。設定後に `openblas_get_num_threads` で値を読み戻して確認する。libopenblas が見つからない場合はエラーで止まる。Mac では未検証で、Linux（MKL）では OpenBLAS を介さない経路だけ確認した。
- 帯域の上限：a.sum による read は 1/2/4 スレッドで 64 GB/s のまま伸びなかった。一方、GEMV（436 MB）は多スレッドで 100 GB/s に達した（M3 の公称値は 102.4 GB/s）。そこで summarize.py では decode の帯域上限を max(read, gemv) とする（列名は dec_bw_frac_dram）。

## 2026-12-07 スレッド制御の再修正

- 観測（Mac）：ctypes から `openblas_set_num_threads` を呼ぶ修正を入れても、threads=1 の gemm4096 は 494 GFLOP/s のままだった。読み戻しの assert は通っていた。torch が使う OpenBLAS とは別のインスタンスを操作していたと推定している（未確認）。
- 環境変数で制御した場合の ceilings（Mac）：

| OPENBLAS_NUM_THREADS | read | copy | gemm4096 | gemv |
|---|---|---|---|---|
| 1 | 65.1 GB/s | 81.3 GB/s | 114.6 GFLOP/s | 61.7 GB/s |
| 2 | 68.0 GB/s | 91.3 GB/s | 224.5 GFLOP/s | 92.4 GB/s |
| 4 | 68.0 GB/s | 90.5 GB/s | 435.8 GFLOP/s | 91.2 GB/s |

  GEMM はスレッド数にほぼ比例した。GEMV は 2スレッドで約92 GB/s に飽和した。
- 修正：ctypes による制御をやめた。OpenBLAS の build では、main がスレッド数ごとに `OPENBLAS_NUM_THREADS=t` を付けて自分自身を別プロセスで実行し直す。`set_threads()` は環境変数とスレッド数が一致していることを assert で確かめる。env_cpu.json に OPENBLAS_NUM_THREADS を記録する。
- 未説明の観測：環境変数を付けずに threads=1 とした実行で、GEMV が 142.8 GB/s になった。436 MB の行列なのに M3 の公称 DRAM 帯域 102.4 GB/s を上回る。原因は分かっていない。この行は破棄し、上限には使わない。

## 2026-12-07 層2 本計測（Mac、fp32、threads=4、reps=3、B=1,4）

- ceilings（OPENBLAS_NUM_THREADS で制御）：threads=4 で read 67.7 GB/s、gemv 80.2 GB/s、gemm4096 417 GFLOP/s。
- summarize.py の不具合を直した。`r.dtype` は列の値ではなく Series 自体の dtype を返すため、pred_mb_per_tok が常に bf16 で計算されていた。比はどれも BYTES に比例するので、速度比と上限比は変わらない。変わるのは pred_mb_per_tok の絶対値だけである（再実行して確認した）。
- 判定と仮説は HANDOFF.md の「次にやること」4〜5に記載した。

## 2026-12-07 rows スイープと Roofline 図

- `bench_cpu.py --rows` を追加した。436 MB の重みに対し、F.linear を rows=1,2,4,8,16 で実行し、実効帯域と GFLOP/s を data/results/rows_cpu.csv に書き出す。スレッド制御は ceilings と同じ仕組み（スレッド数ごとに別プロセスで実行）を使う。
- `src/roofline.py` を追加した。2×2 の図で、行は PF/DE、列は decode/prefill である。上限線は実測の max(read, gemv) と gemm4096 を使い、rows_cpu.csv があれば decode の図に重ねる（演算強度は fp32 で r/2 FLOP/B）。点の演算強度は層1の解析値で、summarize.py に pf_intensity、dec_intensity、dec_gflops_eff の列を追加した。
- 参考（Linux 4コア、MKL、計測対象ではない）：rows スイープの実効帯域は rows=1 で 51 GB/s、2 で 50 GB/s、4 で 22 GB/s、8 で 16 GB/s、16 で 15 GB/s だった。行数が4以上で帯域が大きく落ちる。Mac（OpenBLAS）でも同じ傾向になるかは未確認である。

## 2026-12-07 rows スイープの結果（Mac、OpenBLAS）

- F.linear の実効帯域（GB/s、重み 436 MB、fp32）：

| threads | r=1 | r=2 | r=4 | r=8 | r=16 |
|---|---|---|---|---|---|
| 1 | 45.0 | 12.3 | 14.1 | 11.5 | 8.1 |
| 2 | 69.0 | 18.9 | 18.7 | 19.0 | 15.6 |
| 4 | 74.2 | 31.4 | 31.3 | 30.7 | 24.6 |

- 観測：threads=4 では、r=1（GEMV の経路）の 74 GB/s に対し、r が2以上になると 25〜31 GB/s に下がる（r=1 の 33〜42%）。r=2 は r=1 の2倍の FLOPs を、r=1 の約0.85倍の時間でしか処理できていない。
- モデルの decode 帯域との対応（threads=4）：
  - Vanilla、B=1（全 GEMM が r=1）：63 GB/s で、r=1 の 85% にあたる。
  - PHOTON、B=1（主な GEMM は r=2〜8）：32〜33 GB/s で、r=2〜4 の値（31 GB/s）とほぼ等しい。
  - Vanilla、B=4（r=4）：24〜32 GB/s。
  - PHOTON、B=4（r=4〜32）：18〜20 GB/s。
- 推論：予測1が外れた主因は、OpenBLAS の細長い GEMM（r≥2）が GEMV ほど帯域を使えないことにある。PHOTON の構造上の bytes 削減はモデル通りだが、この BLAS では速度比が約半分になる。したがって予測1の速度比は、BLAS の実装に依存する量として扱う。
- 未確認：
  - r≥2 で帯域が落ちるのが OpenBLAS 固有の性質か。Linux の MKL でも r=4 で 50 GB/s から 22 GB/s に下がったので、OpenBLAS に限らない可能性がある。
  - Accelerate（AMX）や bf16 で同じことが起きるか。

## 2026-12-07 BLAS を切り替えて計測する準備

- bench_cpu.py は、torch の build の BLAS_INFO を読んで BLAS を判別するようにした。OpenBLAS 以外の結果は、ファイル名に `_<blas>` を付けた別ファイル（例：rows_cpu_accelerate.csv）に書く。env_cpu*.json には blas と、スレッド数を指定した環境変数の値を記録する。
- スレッド制御は、OpenBLAS では OPENBLAS_NUM_THREADS、Accelerate では VECLIB_MAXIMUM_THREADS を使い、スレッド数ごとに別プロセスで実行する。VECLIB_MAXIMUM_THREADS が AMX 経路にも効くかは未確認である。ceilings の gemm がスレッド数に応じて変わるかで判断する。
- Accelerate 版の torch は、conda とは別の venv に pip で入れる。PyPI の macOS arm64 wheel が Accelerate を使うかは未確認なので、BLAS_INFO で確かめる。conda-forge で libblas を実行時に差し替える方式は、BLAS_INFO が実際に使われる BLAS を表さないので使わない。

## 2026-12-07 Accelerate 版 torch での ceilings と rows スイープ（Mac）

- 環境：venv に pip で torch を入れた。BLAS_INFO=accelerate。スレッド数は VECLIB_MAXIMUM_THREADS で指定した。
- ceilings（threads=1/2/4）：

| 項目 | threads=1 | threads=2 | threads=4 |
|---|---|---|---|
| gemm4096（GFLOP/s） | 1305 | 1234 | 1258 |
| gemv（GB/s） | 67.0 | 65.0 | 65.5 |
| read（GB/s） | 61.5 | 64.3 | 86.4 |

  GEMM は OpenBLAS（threads=4 で 417）の約3倍で、スレッド数に依存しない。AMX を使っていると推定するが、未確認である。VECLIB_MAXIMUM_THREADS は GEMM と GEMV の性能を変えなかった。threads 列は指定値としてだけ扱う。
- rows スイープの実効帯域（GB/s）：r=1 で 67.8〜68.1、r=2〜16 で 29.2〜31.6。スレッド数による差はない。
- 観測：r が2以上になると帯域が r=1 の約45%に下がる。この傾向は OpenBLAS（threads=4 で 74→31）とも MKL（Linux で 51→22）とも同じである。3つの BLAS とも、r≥2 での低下率がほぼ同じ（42〜46%）だった。
- 推論（未検証）：r≥2 で帯域が落ちるのは、特定の BLAS の欠陥ではなく、GEMM の一般的な実装に共通する性質である可能性が高い。候補は、B 行列（重み 436 MB）を詰め直す packing によって DRAM へのアクセスが約2倍になることである。この場合、PHOTON の B=1 decode の速度比が予測の約半分になるのは、汎用 BLAS を使う限り CPU ではどこでも起こりうる。
- 検証案（提案）：重みを L2 に収まる大きさのタイルに分け、タイルごとに F.linear を呼ぶ。packing が L2 の中で済めば、r≥2 でも r=1 に近い帯域が出るはずである。

## 2026-12-07 packing 仮説の検証用に tiles スイープを実装

- `bench_cpu.py --tiles` を追加した。重み 436 MB を出力次元方向に tile_rows 行ずつ分け（256、1024、4096、16384 行と、分割しない 65536 行）、タイルごとに F.linear を呼ぶ。r=1,2,4,8,16 について実効帯域を data/results/tiles_cpu{TAG}.csv に書き出す。
- 判定基準（事前に固定する）：L2 に収まるタイル（256 行で 1.7 MB、1024 行で 6.8 MB）で r≥2 の帯域が r=1 に近づき（目安は r=1 の 80% 以上）、タイルを大きくすると rows スイープの値（約45%）に戻るなら、packing 仮説を支持する。タイルの大きさによらず低いままなら棄却し、別の原因（GEMM の小 M カーネル自体の効率など）を検討する。
- 交絡要因：タイル数が多いほど Python からの呼び出しのオーバーヘッドが増える。256 行のタイルでは 256 回の呼び出しになる。r=1 の列も同じオーバーヘッドを含むので、比較は同じ tile_rows の r=1 に対する比で行う。
- 参考（Linux、MKL、threads=4、計測対象ではない）：r=4 の帯域は、256 行のタイルで 31.4 GB/s、分割なしで 22.2 GB/s だった（同じ tile の r=1 はそれぞれ 38.2 と 52.0）。r=8 は 24.0 と 15.2 だった。改善は部分的で、判定基準を満たしていない。

## 2026-12-07 tiles スイープの結果（Mac、threads=4）：packing による DRAM 往復の仮説を棄却

- 実効帯域（GB/s）。括弧内は同じ tile の r=1 に対する比。

| BLAS | tile_rows | r=1 | r=2 | r=4 | r=8 | r=16 |
|---|---|---|---|---|---|---|
| OpenBLAS | 256 | 58.4 | 23.6 (0.40) | 29.8 (0.51) | 29.1 (0.50) | 21.8 (0.37) |
| OpenBLAS | 1024 | 68.2 | 33.8 (0.50) | 33.6 (0.49) | 32.6 (0.48) | 24.5 (0.36) |
| OpenBLAS | 65536（分割なし） | 69.1 | 31.4 (0.45) | 30.6 (0.44) | 30.9 (0.45) | 24.9 (0.36) |
| Accelerate | 256 | 61.2 | 29.4 (0.48) | 29.2 (0.48) | 29.0 (0.47) | 28.7 (0.47) |
| Accelerate | 1024 | 65.0 | 18.7 (0.29) | 18.7 (0.29) | 18.6 (0.29) | 22.8 (0.35) |
| Accelerate | 65536（分割なし） | 67.8 | 30.8 (0.45) | 31.4 (0.46) | 30.7 (0.45) | 30.7 (0.45) |

- 判定：棄却する。事前に決めた基準（L2 に収まるタイルで r≥2 の帯域が r=1 の80%以上に戻る）を、どちらの BLAS でも満たさなかった。比の最大は 0.51 である。重みが L2 に収まる大きさでも、r≥2 の処理速度は約30 GB/s で頭打ちになる。DRAM の帯域が律速しているのではない。
- 観測：
  - r≥2 での帯域は、r（FLOPs は r に比例する）にも tile の大きさにもほとんど依存せず、約30 GB/s で一定である。B を1バイト処理するのにかかる時間が一定だということになる。
  - OpenBLAS ではスレッド数に依存する（rows スイープの r=2：1スレッドで 12.3 GB/s、4スレッドで 31.4 GB/s）。
  - Accelerate の tile=1024 で 18.7 GB/s まで下がるのは、原因が分からない。
- 推論（未検証）：律速しているのは DRAM の往復ではなく、GEMM の経路で B を処理するときの計算側の処理量である。候補は、packing による並べ替えそのものの処理量と、M が小さいときのカーネルの効率である。F.linear は x @ wᵀ（B を転置して読む形）なので、転置レイアウトへの対応も候補に入る。
- 次の検証案（提案）：
  - (i) 重みを転置済みの連続配置（D×N）で持ち、x @ wt として計算する。B のレイアウトを変えたときに帯域が変わるかを見る。
  - (ii) タイルごとに r 回 GEMV を呼ぶ。2回目以降は L2 から読むので、GEMV の経路で r≥2 をどこまで処理できるかが分かる。

## 2026-12-07 BLAS 内部の調査を打ち切る

- 調査の目的は、decode の予測誤差（予測1：7〜8倍に対して実測 3.3〜4.1倍）を説明することだった。次の3点で、この目的は達した。
  1. PHOTON は B=1 でも細長い GEMM（r=2〜8）になる。
  2. GEMV から細長い GEMM に移ると実効帯域が下がる。OpenBLAS と Accelerate（Mac M3）、MKL（Linux、参考値）のすべてで観測した。
  3. 「packing で DRAM の往復が増える」という仮説は、事前に決めた基準で支持されなかった。
- 結論：行列の形状に依存しない単一の Roofline では、PHOTON の decode 性能を十分に予測できない。細長い GEMM が遅い原因は、この研究の範囲では解明しない。
- 主張の範囲：Mac M3 での OpenBLAS と Accelerate、fp32 の結果である。MKL の結果は別の機械での参考値である。
- 検証案 (i)（転置済みレイアウト）と (ii)（タイルごとの GEMV）は実施しない。`--tiles` の実装は記録として残す。

## 2026-12-07 形状を考慮した decode 予測（予測モデルの改善）

- 目的：原因の解明ではなく、予測の改善である。BW_eff(r) は独立に測った microbenchmark（rows_cpu.csv、OpenBLAS、threads=4）の値をそのまま使い、PHOTON の実測に合わせた調整はしない。
- 予測式：
  - 通常の Roofline：t = (W + KV) / BW_dram。BW_dram = max(read, gemv) = 80.2 GB/s とする。
  - 形状考慮：t = Σ_r W_r / BW_eff(r) + KV / BW_dram。W_r は層1のモデルで、decode の重み bytes を GEMM の行数 r ごとに集計したものである（cost_model.ROWS）。
  - BW_eff(r) には、測定した行数のうち r 以下で最大のものの値を使う。r>16 では r=16 の値を使う（shortcut）。
  - KV の読み出しは、どちらの式でも BW_dram で割る。
- 実装：
  - cost_model.py は、ROWS に dict を入れると decode の重み bytes を行数ごとに集計する。self_check で、行数ごとの合計が decode の重み bytes と一致することを確認している。
  - summarize.py に、pred_dec_s_roofline、pred_dec_s_shape、err_roofline、err_shape、dec_speedup_pred_shape の列を追加した。fp32 の行だけを対象とする。
- 結果（Mac、OpenBLAS、fp32、threads=4。誤差 = 予測/実測 − 1）：

| 条件 | 通常の Roofline の誤差 | 形状考慮の誤差 |
|---|---|---|
| PHOTON、B=1 | −59〜−61% | −17〜−20% |
| PHOTON、B=4 | −75〜−77% | −27〜−34% |
| Vanilla、B=1 | −21〜−31% | −16〜−26% |
| Vanilla、B=4 | −60〜−76% | −25〜−42% |

  vanilla_MHA に対する decode 速度比：

| 条件 | 実測 | 通常の Roofline | 形状考慮 |
|---|---|---|---|
| PHOTON、B=1 | 3.28〜4.14 | 6.55〜7.91 | 3.45〜4.19 |
| PHOTON、B=4 | 6.23〜7.38 | 8.22〜11.82 | 5.96〜7.54 |

- 観測：形状を考慮すると、PHOTON の速度比の予測誤差は ±10% 以内（+5〜−10%）に縮まった。GQA8 の速度比は +8〜+22% の過大評価が残った。絶対時間は、形状を考慮しても全条件で過小評価（−16〜−42%）のままである。層1で無視した項（活性値、norm、softmax、カーネル呼び出しのオーバーヘッド）と、KV 読み出しの実効帯域が考えられるが、検証していない。比をとるとこの共通の偏りが打ち消し合うと推論している。
- 結論：単一の Roofline では、PHOTON の decode 速度比が約2倍に過大評価される。独立に測った形状別の実効帯域を使えば、速度比は実測と整合する。

## 2026-12-07 系列長スイープの設計

- 目的：生成長を固定してプロンプト長だけを変え、系列長の効果を分離する。PF と DE ではプロンプト長と生成長が同時に変わっていたためである。
- 条件：prompt = 128、512、2048、4096、gen = 128、B = 1、4、4モデル、reps = 3、fp32、OpenBLAS、threads=4。regime の名前は P{prompt}G{gen} とし、bench_cpu.csv に追記する（列の構成は変えない）。
- 測定・集計する項目：prefill 時間、decode 時間、KV 容量（解析値、kv_gib）、予測誤差（通常の Roofline と形状考慮の両方）、vanilla_MHA に対する速度比。
- メモリの見積もり：B=4、prompt 4096 の vanilla_MHA は、KV だけで fp32 で約3.6 GB になる（16 GB の機械で実行可能と判断した）。

## 2026-12-07 系列長スイープの結果（Mac、OpenBLAS、fp32、threads=4、gen=128、reps=3 の中央値）

- 再現性：P2048G128 は PF と同じ条件である。別の時刻に実行した PF と比べると、photon_hier の B=1 decode は 1.424 s と 1.487 s（−4%）、vanilla_MHA の B=1 prefill は 7.35 s と 6.97 s（+5%）だった。5% 以内に収まった。
- vanilla_MHA に対する速度比（prompt = 128 / 512 / 2048 / 4096）：

| 指標 | B | HierGen | RecGen |
|---|---|---|---|
| prefill | 1 | 5.2 / 9.9 / 13.9 / 17.1 | 4.5 / 9.6 / 13.6 / 17.1 |
| prefill | 4 | 8.6 / 13.9 / 15.0 / 19.6 | 8.5 / 14.2 / 15.2 / 19.7 |
| decode | 1 | 3.0 / 3.2 / 3.8 / 4.4 | 3.3 / 3.6 / 4.2 / 4.8 |
| decode | 4 | 4.8 / 6.0 / 6.3 / 8.8 | 5.4 / 6.5 / 7.1 / 9.7 |
| 合計（prefill + 128 トークン decode） | 1 | 3.1 / 3.9 / 6.5 / 9.7 | 3.4 / 4.3 / 7.0 / 10.2 |
| 合計（prefill + 128 トークン decode） | 4 | 5.0 / 7.4 / 10.1 / 15.4 | 5.6 / 7.9 / 10.9 / 16.1 |

- 観測：
  - decode の ms/token は、PHOTON ではプロンプト長によらずほぼ一定だった（B=1 で、hier は 11.1〜11.8、rec は 10.1〜10.7）。vanilla_MHA は 35.5 から 49.3 に増えた。decode の速度比がプロンプト長とともに大きくなるのは、Vanilla 側の KV 読み出しが増えるためである。
  - KV 容量（解析値、B=4、prompt 4096）：vanilla_MHA 3.35 GiB、HierGen 0.26 GiB（1/13）、RecGen 0.05 GiB（1/64）。
- decode の予測（B=1）：
  - 形状考慮の予測は、プロンプト長に対する傾向を再現した。hier は 3.25 / 3.36 / 3.77 / 4.30、rec は 3.59 / 3.71 / 4.19 / 4.83 で、実測との誤差は +8〜−2% だった。
  - 通常の Roofline は 6.2〜9.2 と予測し、どのプロンプト長でも約2倍の過大評価だった。
  - B=4 では、形状考慮の予測の誤差は +13〜−8% だった。
  - 絶対時間の誤差（err_shape）は、PHOTON で −15〜−29%、vanilla_MHA で −14〜−31% だった。
- prefill の予測（FLOPs 比）からのずれ：
  - 短いプロンプトでは実測が予測を下回る（prompt 128、B=1 で 5.2 対 12.7）。PHOTON の Enc1 は 32 位置しかなく、GEMM 上限に対する比が 0.26〜0.29 と低い。
  - 長いプロンプトでは実測が予測を上回る（prompt 4096、B=1 で 17.1 対 14.6）。Vanilla の GEMM 上限に対する比が 0.69 に下がる。推論：O(n²) の attention の割合が増え、その部分の実効性能が GEMM より低い（未検証）。
  - FLOPs 比による予測は、両者の実効性能が同じという仮定に依存している。
- 異常（GQA8）：
  - KV は MHA の 1/4 なのに、decode の速度比は 1.07〜1.14 にとどまった。
  - ms/token のプロンプト長に対する増分（128 から 4096 まで）は、GQA8 で +13.2 ms、MHA で +13.8 ms とほぼ同じだった。
  - 推論（未検証）：CPU の SDPA の enable_gqa 経路が KV を全ヘッド分に展開しているため、KV 読み出しが減っていない。この場合、GQA ベースラインは実装の制約で不利になっており、GQA との比較は保留する。
- 主張の範囲：Mac M3、OpenBLAS、fp32、ランダム重み、prompt ≤ 4096、gen = 128 の結果である。品質（層3）は扱っていない。

## 2026-12-07 GQA の KV 読み出し確認用の microbenchmark（--attn）

- 内容：16層分の decode attention（クエリは1位置、マスクなし）を順に実行し、時間と、KV bytes から見た実効帯域を測る。条件は kv_heads=32（MHA）と 8（GQA8）、B=1 と 4、ctx=128、512、2048、4224 である。実装は次の3つを比べる。
  - sdpa：現行の bench と同じく、SDPA を enable_gqa で呼ぶ。
  - grouped：KV を共有する4つのクエリヘッドを、長さ4のクエリ列として1回の SDPA に渡す。KV を展開しない。
  - repeat：repeat_interleave で KV を明示的に展開してから SDPA を呼ぶ。
  3つの出力が一致することを assert で確かめる。出力先は data/results/attn_cpu{TAG}.csv。
- 判定基準（事前に固定する）：Mac（OpenBLAS、threads=4）の ctx≥2048 で、grouped が sdpa より20%以上速ければ、「enable_gqa の経路は KV 読み出しを減らしきれていない」と判断する。その場合は bench の decode（n=1、kv≠h）を grouped に切り替え、vanilla_GQA8 を再計測する（提案）。
- 参考（Linux、MKL、threads=4、計測対象ではない）：ctx=4224、B=1 で、MHA の sdpa は 34.8 ms、GQA8 は sdpa 24.1 ms、grouped 11.6 ms、repeat 210.5 ms だった。enable_gqa は repeat ほど KV を展開してはいないが、grouped の約2倍の時間がかかった。KV が 1/4 なら MHA の 1/4 の時間（約8.7 ms）が期待されるのに対し、grouped は MHA の 1/3 だった。

## 2026-12-07 --attn の結果（Mac、OpenBLAS、threads=4）と GQA の decode 実装の変更

- KV から見た実効帯域（GB/s）と時間：

| kv_heads | B | ctx | sdpa | grouped | repeat |
|---|---|---|---|---|---|
| 32（MHA） | 1 | 2048 / 4224 | 64.6 / 66.1（6.76 / 13.61 ms） | ― | ― |
| 8 | 1 | 2048 / 4224 | 32.7 / 29.7（3.33 / 7.56 ms） | 48.3 / 51.8（2.26 / 4.34 ms） | 8.1 / 5.7 |
| 8 | 4 | 2048 / 4224 | 37.1 / 31.9（11.77 / 28.16 ms） | 53.7 / 54.5（8.12 / 16.51 ms） | 5.5 / 5.3 |

- 判定：事前に決めた基準（ctx≥2048 で grouped が sdpa より20%以上速い）を満たした。時間の短縮は 31〜43% だった。enable_gqa の経路は KV を全ヘッド分に複製してはいない（repeat はさらに4〜9倍遅い）が、KV の実効帯域が MHA の約半分にとどまる。
- 変更：Layer.forward で decode（n=1）かつ kv≠h のときは、grouped の方式（g 個のクエリヘッドを長さ g のクエリ列として1回の SDPA に渡す）を使う。prefill と MHA は変更しない。`--check`（GQA で KV キャッシュを使って逐次計算した結果が一括計算と一致すること）が通ることを確認した。
- 参考（Linux、MKL、gen=32、reps=1、計測対象ではない）：vanilla_GQA8 の ms/token が prompt 128 から 4096 までに増える量は、変更前は +67.8 ms、変更後は +16.1 ms になった。同じ実行での vanilla_MHA の増分は +93.3 ms と +53.7 ms で、実行ごとのばらつきが大きい。
- 未解決：変更前の bench では GQA8 の ms/token の増分（Mac で +13.2 ms）が、--attn の sdpa から見込まれる増分（約 +7.2 ms）を上回っていた。bench では KV キャッシュのスライスが非連続であることなど、microbenchmark との違いがある。今回の変更後に再計測した増分で判断する。
- 次：bench_cpu.csv から変更前の vanilla_GQA8 の行を除き、vanilla_GQA8 だけを PF/DE と系列長スイープで再計測する。

## 2026-12-07 vanilla_GQA8 の再計測（grouped decode、Mac、OpenBLAS、fp32、threads=4）

- 変更前の GQA8 の行を bench_cpu.csv から除いてから再計測した（変更前のファイルは Mac に bench_cpu.csv.bak として残っている）。
- GQA8 の ms/token（prompt = 128 / 512 / 2048 / 4096、gen = 128）：
  - B=1：31.5 / 32.3 / 35.1 / 39.2（変更前は 31.4 / 32.7 / 37.5 / 44.6）
  - B=4：19.0 / 21.2 / 26.5 / 32.6（変更前は 20.2 / 21.9 / 28.6 / 38.0）
- prompt 128 から 4096 までの増分（B=1）は +7.6 ms（変更前は +13.2 ms、MHA は +13.8 ms）になった。KV が 1/4 になる分が速度に表れるようになった。ただし --attn の grouped から見込まれる増分（約 +4.0 ms）よりはまだ大きい。差の原因（KV キャッシュのスライスが非連続であることなど）は調べない。
- vanilla_MHA に対する GQA8 の decode 速度比：B=1 で 1.13 / 1.14 / 1.20 / 1.26（形状考慮の予測は 1.15 / 1.18 / 1.28 / 1.41）、B=4 で 1.21 / 1.18 / 1.15 / 1.28（同 1.16 / 1.20 / 1.37 / 1.56）。
- 形状考慮の予測の誤差（GQA8）は、B=1 で −16〜−25%、B=4 で −16〜−43% だった。長い文脈で過小評価が大きくなる。推論：予測式は KV を BW_dram（80 GB/s）で割っているが、GQA の attention は実測で最大約 54 GB/s しか出ない。
- PHOTON の GQA8 に対する速度比（より強いベースラインに対する比較）：

| 指標 | B | HierGen | RecGen |
|---|---|---|---|
| decode | 1 | 2.67 / 2.80 / 3.16 / 3.49 | 2.94 / 3.17 / 3.49 / 3.83 |
| decode | 4 | 3.95 / 5.10 / 5.48 / 6.91 | 4.51 / 5.50 / 6.22 / 7.61 |
| 合計（prefill + 128 トークン） | 1 | 2.74 / 3.36 / 5.58 / 8.60 | 2.97 / 3.75 / 5.97 / 9.07 |
| 合計（prefill + 128 トークン） | 4 | 4.15 / 6.39 / 9.22 / 13.75 | 4.69 / 6.82 / 9.93 / 14.31 |

- KV 容量（解析値、prompt 4096）：B=1 で GQA8 0.21 GiB、HierGen 0.065 GiB、RecGen 0.013 GiB。B=4 で GQA8 0.84 GiB、HierGen 0.26 GiB、RecGen 0.05 GiB。
- 結論：GQA8 を基準にしても、PHOTON の優位はプロンプト長とともに大きくなる。B=1、prompt 4096 では、decode が 3.5〜3.8倍、合計が 8.6〜9.1倍だった。GQA との比較の保留を解除する。

## 2026-12-07 図の作成スクリプト（src/figures.py）

- 依頼された図1〜4に、次の3枚を加えた。
  - 図5：decode の ms/token の絶対値（実測と形状考慮の予測）。PHOTON がプロンプト長によらず一定で、Vanilla だけが増えることを直接示す。
  - 図6：decode 時間の予測誤差（通常の Roofline と形状考慮）。予測モデルを改善したことの根拠になる。
  - 図7：BW_eff(r)。形状考慮の予測に使った独立 microbenchmark の値である。
- 図3（Roofline）は既存の roofline.py をそのまま使う。
- 図4の表現：
  - 実測は実線で、3回の中央値を結び、最小〜最大を帯で示す。速度比の範囲は、同じ rep 番号の vanilla_MHA と組にして求める。
  - 予測は破線（prefill は FLOPs 比、decode は形状考慮）と点線（decode の通常の Roofline）で示す。
  - prefill と decode を行、B=1 と B=4 を列に分ける。
- 図1と図2は層1の解析値で、128〜16384 を描く。fp32 を前提とし、実測した範囲（4096 まで）の境界に点線を引く。
- ラベルは英語にした（matplotlib の日本語フォントに依存しないため）。日本語の説明は記事のキャプションで補う。
- 動作確認：summary の中央値に ±3% のノイズを加えた合成の生データで、描画とレイアウトを確かめた。実データでの出力は Mac で行う。

## 2026-12-07 figures.py の修正（Mac の実データで出力した後）

- 右端ラベルの配置：近接する2本（HierGen と RecGen など）のラベルが重なったり、値の大小と上下が逆になったりしていた。描画を確定させた後に、値の順に並べて縦に 9 pt 以上離して置くようにした（place_labels）。
- 速度比の帯：同じ rep 番号の vanilla_MHA と組にする方式をやめ、「vanilla_MHA の中央値 / 各 rep の値」に変えた。GQA8 は別の時刻に再計測したので、rep 番号で組にしても同時刻の組にはならないためである。帯は各モデル自身の3回のばらつきを表す。
- 観測（Mac の図、変更前）：prefill、B=1、prompt 128 の GQA8 で、帯の下端が約 0.75 まで広がっていた。prefill の時間は約 0.4 s と短く、1回の外れ値で比が大きく動く。変更後の帯の幅は Mac で再出力して確認する。
