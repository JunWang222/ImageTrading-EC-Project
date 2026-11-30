"""Shared row lists for Step 9a (multimodal LLM validation).

9a1 (LLaVA) and 9a2 (Qwen) read the same two files, so their scores pair row by row with Steps 6b, 6d and 8a:

  rows_valid.parquet   2023 validation rows of the 5-minute volatility cell, with `rank_in_day`
                       rank_in_day < 40          the 9a evaluation rows (9,640 on 241 days)
                       rank_in_day < PER_DAY_8A  exactly Step 8a's rows (same rule, same seed)
                       the remaining ranks       spare rows, never used for evaluation (e.g. to pick a checkpoint)
  rows_train.parquet   training rows (2016-2022) with `order`; `order < N` is spread evenly over the days for any N,
                       and the subsets are nested (2,000 inside 10,000 inside 50,000)

Keys are `security_index` + `end_index` (as in every predictions file); `row` is the position in Step 6b's
windows_valid / windows_train list. CPU only. The files come from licensed data: team Drive only, not GitHub.

Colab (CPU runtime):  %run "/content/drive/MyDrive/Colab Notebooks/EC/Project/Demo/MindFlow/runs/step9a_shared/make_llm_rows.py"
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "2026-11-28.1"
SEED = 69                 # Step 8a's seed
N_ROWS_8A = 20_000        # Step 8a's N_ROWS
EVAL_PER_DAY = 40         # 9a evaluation rows per day
SPARE_PER_DAY = 10        # extra ranks kept after Step 8a's rows
KEEP_TRAIN = 100_000
TRAIN_SIZES = (2_000, 10_000, 50_000)
KEYS = ["security_index", "permno", "end_index", "decision_date", "label", "row"]


def day_rank(frame, seed=SEED):
    """Rank of every row inside its day after Step 8a's shuffle, `frame.sample(frac=1.0, random_state=seed)`.
    `rank < k` keeps exactly the rows of `shuffled.groupby("decision_date").head(k)`, so the subsets are nested."""
    shuffled = frame.sample(frac=1.0, random_state=seed)
    rank = shuffled.groupby("decision_date").cumcount()
    return rank.reindex(frame.index).to_numpy(), pd.Series(np.arange(len(frame)), index=shuffled.index).reindex(frame.index).to_numpy()


def balanced_order(frame, seed=SEED):
    """An order of the rows in which every prefix is spread evenly over the days: first one row of every day,
    then a second one, and so on (days in shuffled order inside each round)."""
    rank, pos = day_rank(frame, seed)
    order = np.empty(len(frame), np.int64)
    order[np.lexsort((pos, rank))] = np.arange(len(frame))
    return order


def keep(frame, **extra):
    out = frame[[c for c in KEYS if c in frame.columns]].copy()
    for k, v in extra.items():
        out[k] = v
    return out


def valid_rows(va, n_rows_8a=N_ROWS_8A, spare=SPARE_PER_DAY, seed=SEED):
    """Validation rows with rank_in_day < Step 8a's per-day count + `spare`; returns (rows, per_day_8a)."""
    per_day = max(1, n_rows_8a // va.decision_date.nunique())            # as in Step 8a
    rank, _ = day_rank(va, seed)
    out = keep(va, rank_in_day=rank)
    out = out[out.rank_in_day < per_day + spare]
    return out.sort_values(["decision_date", "security_index", "end_index"]).reset_index(drop=True), per_day


def train_rows(tr, n=KEEP_TRAIN, seed=SEED):
    out = keep(tr, order=balanced_order(tr, seed))
    return out[out.order < n].sort_values("order").reset_index(drop=True)


def _metrics(y, p):
    from sklearn.metrics import log_loss, roc_auc_score
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return dict(auc=float(roc_auc_score(y, p)), log_loss=float(log_loss(y, p)), brier=float(np.mean((p - y) ** 2)))


def main():
    here = Path(os.environ.get("MINDFLOW_HERE", "/content/drive/MyDrive/Colab Notebooks/EC/Project/Demo/MindFlow"))
    local = Path(os.environ.get("MINDFLOW_LOCAL", "/content/mindflow"))
    sys.path[:0] = [str(here / "code")]
    import mindflow as mf
    prepared = mf.stage_bundle(here / mf.BUNDLE_NAME, local)
    panels = mf.stage_panels(here, prepared)
    import chartcnn
    import indicator_cnn as ic

    step6d = mf.latest_run(here, "6d")
    assert step6d is not None, "run Step 6d first"
    s6d = json.loads((step6d / "settings.json").read_text())
    step6b = mf.run_folder(here, "6b") / s6d["step6b"]
    cell = next(c for c in s6d["cells"] if c["horizon"] == 1)
    out_dir = here / "runs" / "step9a_shared"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Step 6d run:", step6d.name, "| Step 6b run:", step6b.name, "| cell:", cell["name"])

    store = chartcnn.Store(prepared)
    W = {s: pd.read_parquet(step6b / f"windows_{s}.parquet") for s in ("train", "valid")}
    tr, median = ic.cell_rows(store, cell, "train", W["train"])                  # as Step 8a builds its rows
    va, _ = ic.cell_rows(store, cell, "validation", W["valid"], median)
    print(f"{len(tr):,} training rows on {tr.decision_date.nunique()} days; "
          f"{len(va):,} validation rows on {va.decision_date.nunique()} days")

    V, per_day = valid_rows(va)
    T = train_rows(tr)
    for name, f in (("valid", V), ("train", T)):
        assert not f.duplicated(["security_index", "end_index"]).any(), name
    as_8a = (va.sample(frac=1.0, random_state=SEED).groupby("decision_date").head(per_day)        # Step 8a's own line
               .sort_values(["decision_date", "security_index"]).reset_index(drop=True))
    mine = V[V.rank_in_day < per_day]
    same = set(map(tuple, as_8a[["security_index", "end_index"]].to_numpy())) == set(map(tuple, mine[["security_index", "end_index"]].to_numpy()))
    assert same, "rank_in_day does not reproduce Step 8a's rows"
    ev = V[V.rank_in_day < EVAL_PER_DAY]
    print(f"Step 8a rule: {per_day} rows per day -> {len(mine):,} rows (Step 8a reported 19,762); "
          f"9a evaluation: {len(ev):,} rows on {ev.decision_date.nunique()} days")

    # The saved scores of Steps 6b / 6d on these rows: the numbers the LLMs are compared with.
    pred = pd.read_parquet(step6d / cell["name"] / "predictions.parquet")
    ref = V[["security_index", "end_index", "label", "rank_in_day"]].merge(pred, on=["security_index", "end_index"], how="left", suffixes=("", "_pred"))
    assert len(ref) == len(V) and (ref.label == ref.label_pred).all(), "labels differ from the Step 6d predictions file"
    rows = []
    for name, mask in (("9a evaluation", ref.rank_in_day < EVAL_PER_DAY), ("Step 8a rows", ref.rank_in_day < per_day)):
        for c in [c for c in pred.columns if c.startswith("score_")]:
            rows.append(dict(rows=name, n=int(mask.sum()), model=c[6:]) | _metrics(ref.label[mask].to_numpy(), ref.loc[mask, c].to_numpy()))
    full = [dict(rows="all validation rows", n=len(pred), model=c[6:]) | _metrics(pred.label.to_numpy(), pred[c].to_numpy())
            for c in pred.columns if c.startswith("score_")]
    REF = pd.DataFrame(rows + full)
    print(REF.round(4).to_string(index=False))

    V.to_parquet(out_dir / "rows_valid.parquet", index=False)
    T.to_parquet(out_dir / "rows_train.parquet", index=False)
    REF.to_csv(out_dir / "reference_scores.csv", index=False)
    info = dict(version=__version__, seed=SEED, cell=cell, step6d=step6d.name, step6b=step6b.name,
                bundle=mf.BUNDLE_NAME, panels=panels, indicator_cnn=ic.__version__,
                per_day_8a=int(per_day), eval_per_day=EVAL_PER_DAY, n_train_all=len(tr), n_valid_all=len(va),
                n_valid_saved=len(V), n_eval=len(ev), n_8a=len(mine), n_train_saved=len(T),
                train_sizes={str(n): dict(rows=int((T.order < n).sum()), days=int(T[T.order < n].decision_date.nunique()),
                                          positive_share=float(T[T.order < n].label.mean())) for n in TRAIN_SIZES},
                eval_positive_share=float(ev.label.mean()))
    (out_dir / "rows.json").write_text(json.dumps(info, indent=2, default=str))
    (out_dir / "README.md").write_text(f"""# Step 9a shared rows

Made by `make_llm_rows.py` ({__version__}) from Step 6d run `{step6d.name}` and Step 6b run `{step6b.name}`,
cell `{cell["name"]}`. Keys: `security_index` + `end_index`. `row` is the position in Step 6b's windows list.

- `rows_valid.parquet`, {len(V):,} rows of 2023:
  - evaluation rows: `rank_in_day < {EVAL_PER_DAY}`, {len(ev):,} rows on {ev.decision_date.nunique()} days;
  - Step 8a's rows: `rank_in_day < {per_day}`, {len(mine):,} rows (the evaluation rows are a subset);
  - `rank_in_day >= {per_day}`: spare rows, not for evaluation.
- `rows_train.parquet`, {len(T):,} rows of 2016-2022: use `order < N`. N = {", ".join(f"{n:,}" for n in TRAIN_SIZES)} are the
  agreed sizes; every prefix is spread evenly over the days, and smaller sets are inside larger ones.
- `reference_scores.csv`: AUC, log loss and Brier of the saved Step 6b / 6d scores on the evaluation rows.

Rule: Step 8a's shuffle (`sample(frac=1.0, random_state={SEED})`), then the position inside each day.
Licensed data (WRDS / TAQ): keep in the team Drive, not on GitHub.
""")
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
