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
- パラメータ数の照合：Vanilla Transformer Blocks、PHOTON Ctx Encoder、Converter について論文の表と相対誤差 0.1% 未満（norm 分）であることを self_check() で確認。
