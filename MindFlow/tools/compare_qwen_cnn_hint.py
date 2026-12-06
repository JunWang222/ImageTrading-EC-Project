"""Compare finalized Qwen hint and control runs on the shared reporting rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


KEYS = ["security_index", "end_index"]
META = KEYS + ["decision_date", "label"]
MATCHED_SETTINGS = (
    "model", "model_revision", "bundle_sha256", "input_style", "seed",
    "epochs", "train_rows", "learning_rate", "lora_rank", "lora_alpha",
    "lora_dropout", "lora_targets", "batch_size", "gradient_accumulation",
    "optimizer", "weight_decay", "probe_reference",
)


def compare(control, hint, draws):
    settings = [json.loads((path / "settings.json").read_text()) for path in (control, hint)]
    for field in MATCHED_SETTINGS:
        if settings[0][field] != settings[1][field]:
            raise ValueError(f"Run settings differ for {field}")
    if settings[0].get("cnn_hint") or not settings[1].get("cnn_hint"):
        raise ValueError("Pass the no-hint run first and the hint run second")
    for name in ("train_keys.parquet", "train_eval_keys.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(control / name), pd.read_parquet(hint / name))
    frames = [
        pd.read_parquet(path / "predictions.parquet").set_index(KEYS, verify_integrity=True).sort_index()
        for path in (control, hint)
    ]
    left, right = frames
    pd.testing.assert_frame_equal(left[META[2:]], right[META[2:]], check_dtype=False)
    days = list(left.groupby("decision_date").indices.values())
    if len(left) != 9640 or len(days) != 241 or any(len(day) != 40 for day in days):
        raise ValueError("Expected all 9,640 shared reporting predictions over 241 days")
    cnn = right["cnn_hint_probability"].to_numpy()
    np.testing.assert_allclose(cnn, left["6b_cnn_probability"], rtol=0, atol=1e-7)
    probs = np.column_stack([right["6b_lora_probability"], left["6b_lora_probability"], cnn])
    y = left.label.to_numpy()
    if not (np.isfinite(probs).all() and ((probs >= 0) & (probs <= 1)).all()):
        raise ValueError("Invalid probabilities")
    clipped = np.clip(probs, 1e-15, 1 - 1e-15)
    losses = -np.where(y[:, None] == 1, np.log(clipped), np.log1p(-clipped))
    brier = (probs - y[:, None]) ** 2

    def metrics(idx):
        auc = [roc_auc_score(y[idx], p[idx]) for p in probs.T]
        return np.column_stack([losses[idx].mean(axis=0), auc, brier[idx].mean(axis=0)])

    names = ["qwen_hint", "qwen_no_hint", "cnn"]
    columns = ["log_loss", "auc", "brier"]
    point = metrics(np.arange(len(y)))
    observed = pd.DataFrame(point, columns=columns).assign(model=names, rows=len(y))
    observed["spearman_with_cnn"] = [spearmanr(p, cnn).statistic for p in probs.T]

    rng = np.random.default_rng(42)
    samples = []
    while len(samples) < draws:
        idx = np.concatenate([days[i] for i in rng.integers(len(days), size=len(days))])
        if np.unique(y[idx]).size == 2:
            samples.append(metrics(idx))
    samples = np.stack(samples)
    differences = []
    for j in (1, 2):
        lo, hi = np.quantile(samples[:, 0] - samples[:, j], [0.025, 0.975], axis=0)
        for metric, delta, low, high in zip(columns, point[0] - point[j], lo, hi):
            differences.append(dict(comparison=f"qwen_hint - {names[j]}", metric=metric,
                                    delta=delta, lower_95=low, upper_95=high, bootstrap_draws=draws))
    return observed, pd.DataFrame(differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--hint", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    metrics, deltas = compare(args.control, args.hint, args.draws)
    metrics.to_csv(args.hint / "cnn_hint_comparison.csv", index=False)
    deltas.to_csv(args.hint / "cnn_hint_paired_deltas.csv", index=False)
    print(metrics.to_string(index=False))
    print(deltas.to_string(index=False))


if __name__ == "__main__":
    main()
