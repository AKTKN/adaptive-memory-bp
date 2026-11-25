"""Render the frozen experiment's measurements from aggregate CSV files."""

from pathlib import Path
import pandas as pd

from .bb_io import read


def table(frame, columns, digits=3):
    def format_value(value):
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    out = ["| " + " | ".join(columns.values()) + " |", "|" + "---|" * len(columns)]
    for row in frame[columns.keys()].itertuples(index=False, name=None):
        out.append("| " + " | ".join(format_value(x) for x in row) + " |")
    return "\n".join(out)


METRICS = {
    "model": "モデル",
    "n": "test shot",
    "failed": "失敗件数",
    "fail_pct": "失敗率 (%)",
    "lo95_pct": "95% 下限",
    "hi95_pct": "95% 上限",
    "invalid_pct": "未収束 (%)",
    "wrong_valid_pct": "有効解の論理誤り / 全 shot (%)",
    "mean_iter": "平均反復",
    "p99": "P99反復",
}
PAIRS = {
    "other": "比較先",
    "n": "対応数",
    "primary_only": "主のみ失敗",
    "other_only": "比較先のみ失敗",
    "delta_pp": "差 (pp)",
    "lo95_pp": "95% 下限",
    "hi95_pp": "95% 上限",
    "delta_iterations": "平均反復差",
}


def render(root):
    root = Path(root)
    cfg = read(root / "experiment.json")
    f = read(root / "freeze.json")
    sat = read(root / "saturation.json")
    bank = read(root / "bank.json")
    winner = bank[f["families"][f["primary"]]]
    metrics = pd.read_csv(root / "test_metrics.csv")
    pairs = pd.read_csv(root / "paired.csv")
    curve = pd.read_csv(root / "learning_curve.csv")
    main = metrics[~metrics.model.str.startswith("N")].copy()
    ref = f["ref"]
    a = main.set_index("model").loc[f["primary"]]
    b = main.set_index("model").loc[ref]
    d = pairs.set_index("other").loc[ref]
    parts = [
        "# BB72 実験結果",
        f"回路 `{cfg['circuit']}`、6 ラウンド、$p={cfg['p']}$、最大 {cfg['max_iter']} 反復。"
        f"訓練 {cfg['shots']['train']:,}、validation {cfg['shots']['validation']:,}、test {cfg['shots']['test']:,} shot。"
        "失敗は「有効解なし」と「有効解の論理12ビットのいずれかが誤り」の和である。",
        f"Validation で選ばれた {f['primary']} は {int(a.failed):,} 件 ({a.fail_pct:.3f}%)、"
        f"{ref} は {int(b.failed):,} 件 ({b.fail_pct:.3f}%)。同一 shot 上の差は {d.delta_pp:+.3f} pp "
        f"（paired 95% 区間 [{d.lo95_pp:+.3f}, {d.hi95_pp:+.3f}]）。",
        "## 主比較",
        table(main, METRICS),
        f"下表の符号は {f['primary']} から比較先を引いた値。",
        table(pairs[~pairs.other.str.startswith("N")], PAIRS),
        "## 訓練 shot 数",
        f"中心系列の test と、同じ訓練プールの{cfg['search']['subset_orders']}つの部分集合順序の validation 平均を示す。",
        table(
            curve[curve.family == f["primary"]],
            {
                "n": "訓練 shot",
                "policy": "候補番号",
                "val_mean_pct": "validation 平均 (%)",
                "test_pct": "test 失敗 (%)",
                "test_invalid_pct": "未収束 (%)",
                "test_wrong_pct": "有効論理誤り / 全 shot (%)",
                "test_mean_iter": "平均反復",
                "test_p99": "P99",
            },
        ),
        f"最終モデルと同じ係数が以後すべて選ばれた最初の測定点は {sat['first_same_policy_through_end']:,} shot。"
        f"各点の paired 95% 区間が以後すべて ±{sat['margin_pp']:.2f} pp に入る最初の測定点は {sat['first_all_later_equivalent']:,} shot。"
        f"比較対象は訓練 {cfg['shots']['train']:,} shot の係数である。",
        f"主モデルは候補 {f['families'][f['primary']]}、初期強度 {winner['initial']:.7g}、切片 {winner['bias']:.7g}、"
        f"係数 η={winner['eta']:.7g}、特徴量重みは `{winner['weights']}`。"
        "入力順は README の特徴量表に従う。",
        "![学習曲線](learning_curve.png)",
    ]
    control = pairs.set_index("other").loc["time"]
    parts.append(
        f"局所特徴量を使わない時間依存強度との失敗率差は {control.delta_pp:+.3f} pp "
        f"（paired 95% 区間 [{control.lo95_pp:+.3f}, {control.hi95_pp:+.3f}]）。"
        f"平均反復数差は {control.delta_iterations:+.2f}（95% 区間 [{control.iterations_lo:+.2f}, {control.iterations_hi:+.2f}]）。"
    )
    extra = root / "wills_capped_test.csv"
    if extra.exists():
        parts.extend(
            [
                "## Wills の停止規則を保持した同一予算比較",
                "元の pre=80、後続 leg 60、収束目標100、上流既定の数値処理を使い、総反復上限だけを主比較に合わせた。",
                table(pd.read_csv(extra), METRICS),
                table(pd.read_csv(root / "wills_capped_test_paired.csv"), PAIRS),
            ]
        )
    full = root / "full_budget_matched_metrics.csv"
    if full.exists():
        parts.extend(
            [
                "## 片セクターでの Wills 原予算",
                "同じ test prefix 上の比較。",
                table(pd.read_csv(full), METRICS),
                table(pd.read_csv(root / "full_budget_matched_paired.csv"), PAIRS),
            ]
        )
    joint = root / "supplement" / "z_joint"
    if (joint / "metrics.csv").exists():
        sroot = root / "supplement" / "z_joint_fit"
        parts.extend(
            [
                "## 両セクターの Z メモリ",
                "片セクターの係数を転用したモデル、両セクターで調整したモデル、同一 shot 上の比較法を示す。",
            ]
        )
        if (sroot / "freeze.json").exists():
            j = read(sroot / "freeze.json")
            parts.append(
                f"両セクター訓練 {j['fit_shots']:,}、validation {j['validation_shots']:,} で選んだ joint_refit は "
                f"{j['family']}、候補番号 {j['policy']}。"
            )
        parts.extend(
            [
                table(pd.read_csv(joint / "metrics.csv"), METRICS),
                "Wills の原設定は同じ test の指定 prefix 上だけで比較した。",
                table(pd.read_csv(joint / "full_budget_matched_metrics.csv"), METRICS),
            ]
        )
        jm = pd.read_csv(joint / "metrics.csv").set_index("model")
        if "joint_w0" in jm.index:
            cal = jm.loc["joint_refit"]
            w0 = jm.loc["joint_w0"]
            j = read(sroot / "freeze.json")
            model = bank[j["policy"]]
            parts.append(
                f"両セクターでは {model['family']}、初期強度 {model['initial']:.7g}、"
                f"切片 {model['bias']:.7g}、重み `{model['weights']}` を選んだ。"
                f"探索的に重みだけを0とした対照は {int(w0.failed)}/{int(w0.n)} 件"
                f"（未収束 {int(w0.invalid)} 件）、元のモデルは {int(cal.failed)}/{int(cal.n)} 件"
                f"（未収束 {int(cal.invalid)} 件）。"
            )
    tem = root / "supplement" / "tempo_x"
    if (tem / "metrics.csv").exists():
        parts.extend(
            [
                "## TEMPO 論文条件の検算",
                table(pd.read_csv(tem / "metrics.csv"), METRICS),
                "論文・補足資料の BB72、X メモリ、$p=0.003$ の単一軌道は 232/15,000 件、"
                "未収束6件、有効解の論理誤り226件、平均22.36、P99は187。この論文値は $p=0.003$ に対応する。表は表示した run の独立標本である。"
                " [参照](https://arxiv.org/abs/2611.21086)",
            ]
        )
    parts.append(
        "全候補、重み、訓練集計、validation の個別再標本化、test の shot 別予測と各 split の SHA-256 を同じディレクトリに保存した。"
    )
    (root / "REPORT.md").write_text("\n\n".join(parts) + "\n")
