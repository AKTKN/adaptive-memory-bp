# 学習可能な memory strength による単一軌道の BP 復号

BB72（6ラウンド、回路レベル $p=0.003$）の追加実験、実測学習曲線、Wills 条件および TEMPO-BP 比較は [BB72 実験仕様](docs/BB72.md)、[実験結果](results/bb72/REPORT.md)、[実行済み notebook](bb72_results.ipynb) にあります。YAML を指定する入口は `scripts/run_bb72.sh` です。

Stim の回転表面符号の論理 $Z$ メモリについて、各変数ノードの memory strength を各反復で決定する実験です。データ、C++ 復号器、読みやすい Python の単一 shot 参照実装、学習・検証・比較プログラム、実行済み notebook を同梱します。

## 同梱実験の結果

学習用16,384 shot で決めた係数を固定した。追加確認131,072 shot は別 seed である。失敗率は5ラウンドの1メモリ実験当たりで、未収束も失敗に含めた。

| 復号器 | テスト失敗 / 32,768 | 追加確認失敗 / 131,072 | 追加確認の平均反復 | 追加確認の95%点 |
|---|---:|---:|---:|---:|
| 学習した固定強度 | 191 | 794 | 2.456 | 5 |
| 時間だけで変化する強度 | 166 | 637 | 2.130 | 5 |
| 加算型 | 140 | 591 | 2.171 | 4 |
| 9特徴量平滑化型 | 131 | 557 | 2.519 | 4 |
| Relay-BP、最初の有効解、20×10 | 129 | 553 | 2.384 | 5 |
| Relay-BP、5有効解を探索、20×10 | 120 | 493 | 12.311 | 36 |

平滑化型と validation で選んだ Relay-BP の追加確認での率差は +0.0031 percentage points、paired 95% 区間は [−0.0212,+0.0274]。5解探索の Relay-BP は平滑化型より 0.0488 ポイント低い失敗率を示した。加算型で選ばれた非ゼロ重みは未充足率の +0.35 と posterior 零点強度の −0.20、ドリフトは −0.12、初期強度は 0.05 であった。

平滑化型の学習データを 512、2,048、8,192、16,384 件としたとき、追加確認失敗率は順に 0.7271%、0.4631%、0.4761%、0.4250%。512 件と全量の差は −0.3021 ポイント、paired 95% 区間は [−0.3415,−0.2645]。学習規模の中間で一度悪化している。Validation で固定済みモデルの未充足率の係数だけを0にすると、失敗が24件から291件、未収束が1件から282件に増加した。

## 再現

Linux / WSL、Python 3.12、C++17 / OpenMP が対象です。展開したディレクトリで実行します。実験用 Python と公開版 Relay-BP 用 Python は分けられます。後者に Python 3.14 を使うのは Linux x86-64 バイナリ配布を利用するためです。

~~~bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -c constraints-pilot.txt
uv venv --python 3.14 .venv-relay
uv pip install --python .venv-relay/bin/python relay-bp==0.2.2
export RELAY_PYTHON="$PWD/.venv-relay/bin/python"
python -m unittest discover -s tests -v
python -m membp.reproduce --out runs/pilot --reference-python "$RELAY_PYTHON"
jupyter lab adaptive_memory_bp.ipynb
~~~

同じマシンでデータ生成から再実行し、入力配列、選択係数、shot 別予測、集計を含む49ファイルの内容が一致した。8 threads で基本の学習・評価・追加確認に約168秒を要した（補足診断を除く）。記録は `results/reproducibility.json` にある。

同じ環境に `relay-bp==0.2.2` をインストールした場合、`--reference-python` は省略できます。ノートブックの `MODE="saved"` で同梱結果を確認でき、`MODE="rerun"` でパラメータセルの値を使って再実験します。CLI では `pilot.json` を複製して `--config` で指定します。`--skip-confirmation` と `--skip-additive` で各追加実験を省略できます。Stim が乱数を処理する方法はプラットフォーム・バージョンに依存しうるため、付属の3分割の shot そのものを使う場合は `--data-from results/data` を指定します。追加確認用の shot とそのハッシュ、全手法の予測も同梱しています。出力先には新しいディレクトリを指定します。

## データと評価対象

`surface_code:rotated_memory_z`、$d=5$、5ラウンド、$p=0.003$。Stim 生成回路で `after_clifford_depolarization`、`before_round_data_depolarization`、`after_reset_flip_probability`、`before_measure_flip_probability` をすべて $p$ に設定します。全120検出器と1論理 observable を実際のゲート回路から標本化します。$Z$ 基底メモリを独立の CSS セクターで復号するため、初回の確定検出器と同じ空間座標の検出器72個を使用します。非分解の detector error model（DEM）をこのセクターに射影し、検出器集合と論理作用がともに一致する独立故障項だけを $p\star q=p+q-2pq$ で統合します。得られる $H$ は $72\times301$ 行列で、非零要素は566個です。`sector="joint"` なら全検出器の非分解 DEM で同じ実験を行えます。

各 shot は syndrome $\sigma$ と回路からの論理反転ラベル $\ell$ を持ちます。入力は $\sigma$ と事前既知の $(H,A,p_j)$、ラベルを使うのは学習のスコアと評価だけです。学習16,384、validation 8,192、test 32,768、追加確認131,072で、乱数 seed は順に 17291、28463、39551、90739 です。$T=200$、$\alpha=1$ の flooding min-sum を使用します。各反復終了時に $H\hat e=\sigma$ を判定し、単一軌道の復号器は初回成立時に停止します。1 shot はメモリ実験全体です。

## 復号と更新則

Müller et al. の DMem-BP の式 (3), (4) の記号を用います。$p_j$ は故障機構 $j$ の事前確率、$\Lambda_j(0)=\log((1-p_j)/p_j)$、$M_j(0)=\nu_{j\to i}(0)=\Lambda_j(0)$、$\gamma_j(0)=\gamma_0$ とします。反復 $t$ の最初に $\nu(t-1)$ と観測 syndrome から check-to-variable の $\mu_{i\to j}(t)$ を求めます。すなわち、符号は $(-1)^{\sigma_i}$ と $j$ を除く入力符号の積、絶対値は $j$ を除く入力絶対値の最小値です。ここで
$$
 B_j(t)=\Lambda_j(0)+\sum_{i\in\mathcal N(j)}\mu_{i\to j}(t),\qquad
 D_j(t)=M_j(t-1)-\Lambda_j(0)
$$
を計算し、その時点で利用可能な $c_j(t)$ から $\gamma_j(t)$ を決めます。続いて
$$
 \Lambda_j(t)=(1-\gamma_j(t))\Lambda_j(0)+\gamma_j(t)M_j(t-1),\qquad
 M_j(t)=\Lambda_j(t)+\sum_{i\in\mathcal N(j)}\mu_{i\to j}(t).
$$
$\nu_{j\to i}(t)$ は同じ式で $i$ からのメッセージを除いた和です。$\nu$ と $M$ を各更新後に $[-128,128]$ にクリップし、$\hat e_j(t)=\mathbf 1\{M_j(t)\le0\}$ とします。したがってクリップ前の $M_j(t)=B_j(t)+\gamma_j(t)D_j(t)$ です。

$\Pi$ は $[-0.95,0.95]$ への射影です。以下の2種類を実装しています。

| 更新 | 式 | 共有する学習パラメータ |
|---|---|---|
| 加算型 | $\gamma_j(t)=\Pi(\gamma_j(t-1)+b+w^\top c_j(t))$ | $w\in\mathbb R^F$ と $\gamma_0,b\in\mathbb R$ の $F+2$ 個 |
| 平滑化型 | $g_j(t)=\Pi(\gamma_0+b+w^\top c_j(t))$, $\gamma_j(t)=(1-\eta)\gamma_j(t-1)+\eta g_j(t)$ | 上記に $\eta\in(0,1]$ を加えた $F+3$ 個 |

重みは全ノード・全反復で共有します。加算型には固定の $\eta=1$ を使います。平滑化型の対照として $\eta=1$ に固定した即時型も別々に学習します。即時型で有効なのは切片 $\gamma_0+b$ と $w$ の $F+1$ 個です。固定強度と、$w=0$ で強度が時間だけに依存するモデルも独立に最適化します。推論中の leg、再始動、乱数サンプルはありません。

$L$ をグラフ上の $|\Lambda_j(0)|$ の平均、$s(x)=\operatorname{clip}(x/L,-3,3)$ とします。$r(t-1)=\sigma\oplus H\hat e(t-1)$ です。保存される重みの並びは次の順です。

| # | 特徴量 $c_{j,k}(t)$ | 情報 |
|---|---|---|
| 1 | $s(B_j(t))$ | 当該反復の memory を除いた evidence |
| 2 | $s(D_j(t))$ | 前回 posterior の事前 LLR からのずれ |
| 3 | $s(M_j(t-1)-M_j(t-2))$ | 直近の posterior 変化。初回は0 |
| 4 | $u_j(t)=|\mathcal N(j)|^{-1}\sum_{i\in\mathcal N(j)}r_i(t-1)$ | 近傍の未充足 check 率。次数0なら0 |
| 5 | $z_j(t)=\Pi(-B_j(t)/D_j(t))$ | クリップ前の posterior を0にする強度を許容範囲に射影。$|D|\le10^{-8}$ なら0 |
| 6 | $s((1-2\hat e_j(t-1))\Lambda_j(0))$ | 現在の推定ビット反転による prior cost の変化 |
| 7 | $s(|M_j(t-1)|)$ | 直近の確信度 |
| 8 | $s$ を直近最大6個の $M$ の平均に適用 | 符号付きの履歴。$M(0)$ を含め最初は存在する値だけを平均 |
| 9 | 直近最大6遷移での $\hat e_j$ の反転率 | 判定の振動。初回は0 |

4特徴量モデルは表の1–4番の特徴量、9特徴量モデルはすべてを使用します。$u$ は一つ前の hard decision と現在の観測 syndrome から算出します。現反復の $M_j(t)$ を入力しないので更新は一意に順序付けられます。各特徴量を利用する仮説と、実験上の寄与は別です。例えば guided decimation の先行研究は posterior の信頼度を用いた介入を実証していますが、上記の $z$ と $u$ の組合せは本実験の設計です。

## 学習、検証、統計

正解の物理 fault vector を用いず、各パラメータ候補で復号を最後まで実行します。損失は $\mathbf1\{H\hat e\ne\sigma\ \lor\ A\hat e\ne\ell\}$、すなわち「有効訂正なし」と「有効だが論理誤り」の和です。各 family で訓練失敗件数が最小の係数を選び、同点なら総反復数、さらに同点なら固定の候補番号で決めます。グリッドと固定 seed の連続分布から作った有限個の候補を比較する教師あり経験リスク最小化です。BPTT を使わず、勾配の消失・爆発を学習経路から除いています。学習コードが全サイズについて同一候補の損失をキャッシュしても、モデル選択は各部分集合のラベルだけを参照します。

主実験は plain BP 1、固定18、時間のみ50、4/9特徴量×即時/平滑化各96の計453候補。別に加算型4/9特徴量各96の192候補を評価します。512、2,048、8,192、16,384 shot の入れ子部分集合を用い、主解析は保存順、感度解析は同じ訓練プールの追加11通りのランダム順です。全量では全順序が同じ集合になります。このばらつきは独立した12データセットの信頼区間ではありません。

Validation で4特徴量と9特徴量の平滑化型を比較し、失敗件数、平均反復数の順に主モデルを選びます。比較する Relay-BP の主設定も validation で決定します。係数・学習曲線上のモデル・比較設定を `freeze.json` に固定してから test を開きます。加算型は `additive_freeze.json` に別に固定します。131,072 shot の追加確認は再学習しません。そこでの主比較は validation 選択 Relay-BP で、残り2種の Relay 設定と特徴量の除去は副解析です。

各デコーダの周辺率は Wilson の95%区間。同じ shot 間の率差には、discordant pair の3項分布で $q=P(\mathrm{discordant})$ を nuisance parameter とした制約付き score 区間を計算し、exact McNemar 検定を併記します。主比較の許容幅は事前に絶対 $+0.10$ percentage point と置き、片側95%上限と比較します。群間差は提案法引く比較法です。反復数は実行した BP sweep の実測数です。壁時計時間の優位性は評価対象に含めていません。

## Relay-BP と結果ファイル

参照は公開 Rust 実装 `relay-bp==0.2.2` の `RelayDecoderF64` です。すべて同じ Tanner グラフ、ノイズ事前分布、同じ shot を与えます。$\gamma_0=0.35$、次 leg の分布は $U[-0.254,0.985]$。`relay1_80` は80+60+60反復で最初の有効解、`relay1_20` は20×10反復で最初の有効解、`relay5_20` は同じ20×10の範囲で5回の収束または予算終了まで探索し、得た有効解のうち prior cost 最小の解を選びます。早く収束した leg の未使用反復を他の leg に上乗せしません。乱数は256 shot ごとの固定 shard と seed で再現します。返された訂正は各 shot で $H\hat e=\sigma$ と `success` が一致することを確認します。反復予算を200に制限した研究用の比較であり、原論文の最大301/601 legs とは予算が異なります。

| ファイル | 内容 |
|---|---|
| `adaptive_memory_bp.ipynb` | パラメータ設定、再実験、学習曲線、paired 評価、学習済み係数、1 shot の実行例 |
| `membp/kernel.cpp`, `native.py`, `scalar.py` | CPU バッチ復号、Python API、単一 shot の独立参照実装 |
| `membp/data.py`, `results/data/` | Stim 回路・DEM・グラフ・bit pack した全 shot とラベル |
| `membp/search.py`, `study.py`, `additive.py` | モデル生成、経験リスク最小化、validation による固定 |
| `results/learning_curve.csv`, `validation_curve.csv` | 学習サイズごとの集計および全再標本化結果 |
| `results/test_metrics.csv`, `paired.csv`, `confirmation_metrics.csv`, `confirmation_paired.csv` | モデル別分解と paired 差。加算型は `additive_*` |
| `results/secondary_relay_confirmation.csv`, `outcome_breakdown.csv` | 補足の Relay 設定、収束条件付き論理誤りと返却論理ビットの全 shot 誤り |
| `results/*predictions.npz` | 各モデルにつき [収束フラグ、推定論理ビット、消費反復数] の shot 別配列 |
| `results/feature_ablation_validation.csv` | 固定済み重みの一つだけを0にした validation 診断。再学習なし |
| `results/upstream_parity.json` | $\gamma=0,0.35$ の各2,048 shot で公開実装と照合した結果 |

出典は [Müller et al., arXiv:2506.01779](https://arxiv.org/pdf/2506.01779)、[Relay-BP 実装](https://github.com/trmue/relay)、[Stim の回路生成例](https://github.com/quantumlib/Stim/blob/main/glue/sample/README.md)、[Yao et al., ISIT 2024](https://doi.org/10.1109/ISIT57864.2024.10619083)。

