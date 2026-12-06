"""Fine-tune Qwen attention adapters on the frozen probe's volatility windows."""

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from torch.nn import functional as F

from qwen_eval import LEGEND, MODEL_ID, QUESTION, answer_ids, evaluation_prompt, model_inputs, sha256
from qwen_probe import KEYS, atomic_save, build_inputs, build_shared_inputs, check_signature, run_directory


CNN_HINT = "A CNN trained for this task predicts A with probability {p:.2f}."


def hint_scores(rows, scores, column):
    aligned = rows[KEYS].merge(scores[KEYS + [column]], on=KEYS, how="left", validate="one_to_one")
    values = aligned[column]
    if not values.between(0, 1).all():
        raise ValueError(f"{column} must cover every requested key with probabilities in [0, 1]")
    return values.to_numpy(dtype=float)


def load_cnn_hints(train, valid, report, oof_path, validation_path):
    oof = pd.read_parquet(oof_path, columns=KEYS + ["order", "fold", "score_final_oof"])
    prefix = oof.loc[oof.order.lt(len(train))].sort_values("order")
    if prefix.order.tolist() != list(range(len(train))) or set(prefix.fold) != set(range(5)):
        raise ValueError("Expected one ordered OOF score per shared training row across five folds")
    pd.testing.assert_frame_equal(
        prefix[KEYS].reset_index(drop=True), train[KEYS].reset_index(drop=True),
        check_dtype=False, obj="CNN OOF training prefix",
    )
    metadata = KEYS + ["decision_date", "label"]
    scores = pd.read_parquet(validation_path, columns=metadata + ["score_final"])
    aligned = valid[metadata].merge(scores, on=KEYS, how="left", validate="one_to_one",
                                   suffixes=("", "_cnn"))
    if (not aligned.label.eq(aligned.label_cnn).all()
            or not pd.to_datetime(aligned.decision_date).eq(pd.to_datetime(aligned.decision_date_cnn)).all()):
        raise ValueError("CNN validation dates or labels differ from the shared Qwen rows")
    validation = hint_scores(valid, scores, "score_final")
    if not np.allclose(validation[:len(report)], report["6b_cnn_probability"], rtol=0, atol=1e-7):
        raise ValueError("score_final differs from the existing 6b CNN baseline")
    return hint_scores(train, prefix, "score_final_oof"), validation


def example_logit(model, processor, style, data, index, ids, shared, hints=None):
    _, numbers, charts = data
    image = Image.fromarray(charts[style].image(index)).convert("RGB")
    prompt = evaluation_prompt(style, numbers.iloc[index], shared)
    if hints is not None:
        prompt = prompt[:-len(QUESTION)] + CNN_HINT.format(p=hints[index]) + "\n" + QUESTION
    batch = model_inputs(processor, image, prompt, model.device)
    scores = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float()
    return scores[0] - scores[1]


@torch.no_grad()
def evaluate(model, processor, style, data, indices, ids, shared, hints=None):
    model.eval()
    logits = torch.stack([example_logit(model, processor, style, data, i, ids, shared, hints) for i in indices])
    labels = torch.tensor(data[0].label.iloc[indices].tolist(), device=logits.device, dtype=torch.float32)
    loss = F.binary_cross_entropy_with_logits(logits, labels).item()
    return loss, logits.cpu()


def verify_rows(data, probe, style):
    for split, (rows, _, _) in data.items():
        keys_file = probe / f"{split}_keys.parquet"
        if keys_file.is_file():
            pd.testing.assert_frame_equal(
                rows[KEYS + ["label"]].reset_index(drop=True), pd.read_parquet(keys_file),
                check_dtype=False, obj=f"{style} {split} probe rows",
            )
            continue
        cache = torch.load(probe / style / f"{split}_embeddings.pt", map_location="cpu", weights_only=True)
        if rows[KEYS].to_numpy().tolist() != cache["keys"] or rows.label.tolist() != cache["labels"]:
            raise ValueError(f"{style} {split} keys or labels differ from the frozen probe")


def plot_grid_history(history, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib is unavailable. Learning curve data is in history.csv.", flush=True)
        return

    fig, (loss, auc) = plt.subplots(1, 2, figsize=(9, 3.6))
    epochs = history["epoch"]
    loss.plot(epochs, history["train_eval_loss"], "o-", label="Train (eval mode)")
    loss.plot(epochs, history["selection_log_loss"], "s-", label="Selection")
    loss.set(xlabel="Epoch", ylabel="Log loss", xticks=epochs)
    loss.legend()
    auc.plot(epochs, history["selection_auc"], "o-")
    auc.set(xlabel="Epoch", ylabel="Selection AUC", xticks=epochs)
    fig.tight_layout()
    fig.savefig(output / "learning_curve.png", dpi=180)
    plt.close(fig)


def grid_selection(path, report):
    columns = KEYS + ["decision_date", "label"]
    ranked = pd.read_parquet(path, columns=columns + ["rank_in_day"])
    ranked = ranked.loc[ranked.rank_in_day.between(0, 59)]
    if (ranked[columns + ["rank_in_day"]].isna().any().any()
            or ranked.duplicated(KEYS).any()
            or ranked.duplicated(["decision_date", "rank_in_day"]).any()
            or len(ranked) != 241 * 60
            or not ranked.groupby("decision_date").size().eq(60).all()):
        raise ValueError("Expected 241 days with unique ranks 0–59")
    expected = ranked.loc[ranked.rank_in_day.lt(40), columns]
    pd.testing.assert_frame_equal(
        report[columns].sort_values(KEYS).reset_index(drop=True),
        expected.sort_values(KEYS).reset_index(drop=True),
        check_dtype=False, obj="rank 0–39 reporting rows",
    )
    return ranked.loc[ranked.rank_in_day.between(40, 59)].sort_values(KEYS)


def run_lora(prepared, bundle, output_root, probe, style="6d", epochs=3, max_train=None, run_id=None,
             *, ranked_valid=None, lr=2e-5, rank=8, seed_override=None, finalize=False,
             cnn_oof=None, cnn_validation=None):
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available() or epochs < 1 or (max_train is not None and max_train < 2):
        raise ValueError("Use CUDA, positive epochs and at least two training rows")
    settings = json.loads((probe / "settings.json").read_text())
    prep = json.loads((probe / "preprocessing.json").read_text())
    pred = pd.read_parquet(probe / "predictions.parquet")
    if (settings["model"] != MODEL_ID or settings["target"] != "vol_h1"
            or settings["question"] != QUESTION or settings["legend"] != LEGEND
            or sha256(bundle) != settings["bundle_sha256"]):
        raise ValueError("Model, prompts, target or data differ from the probe reference")
    revision = settings["model_revision"]
    if not revision:
        raise ValueError("Probe reference must record the exact Qwen revision")
    grid = ranked_valid is not None
    if lr <= 0 or not np.isfinite(lr) or rank < 1 or (finalize and not grid):
        raise ValueError("Use positive LR and rank, and ranked validation for final reporting")
    if grid and (settings.get("train_rows_requested") != 50_000 or max_train is not None
                 or not settings.get("shared_train_keys")):
        raise ValueError("The grid requires a completed shared 50k probe and all its training rows")
    if (cnn_oof is None) != (cnn_validation is None) or (cnn_oof is not None and (not grid or style != "6b")):
        raise ValueError("CNN hint requires both score files and the shared 6b grid")
    if cnn_oof is not None:
        for path in (cnn_oof, cnn_validation):
            if not path.is_file():
                raise FileNotFoundError(path)
    selection = grid_selection(ranked_valid, pred) if grid else None
    seed = settings["seed"] if seed_override is None else seed_override
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    print("Loading Qwen and verifying the probe's sample keys", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=revision, use_fast=True)
    if (type(processor.image_processor).__name__ != settings["image_processor_class"]
            or transformers.__version__ != settings["transformers"]):
        raise ValueError("Use the probe's Transformers version and image processor")
    ids = answer_ids(processor.tokenizer)
    if ids != settings["answer_token_ids"]:
        raise ValueError("Tokenizer answer IDs differ from the reference")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda")
    # A full regex excludes visual attention and limits updates to language attention.
    targets = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"
    model = get_peft_model(base, LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=targets, bias="none",
    ))
    shared_train = settings.get("shared_train_keys")
    if shared_train:
        shared_train = Path(shared_train)
        if sha256(shared_train) != settings["shared_train_keys_sha256"]:
            raise ValueError("Shared train keys differ from the probe run")
        reference = pd.concat([pred, selection], ignore_index=True) if grid else pred
        data = build_shared_inputs(prepared, reference, settings, prep, shared_train, settings["train_rows_requested"])
    else:
        data = build_inputs(prepared, pred, settings, prep, settings["train_rows_requested"])
    verified_data = data
    if grid:
        verified_data = {**data, "validation": (data["validation"][0].iloc[:len(pred)], None, None)}
    verify_rows(verified_data, probe, style)
    train, valid = data["train"][0], data["validation"][0]
    train_indices = np.arange(min(max_train or len(train), len(train)))
    if grid:
        order = pd.read_parquet(shared_train, columns=["order"])["order"]
        if order.lt(2_000).sum() != 2_000:
            raise ValueError("Expected 2,000 training rows with order < 2000")
        # build_shared_inputs verifies and sorts the exact ranked training prefix.
        fixed_train = train_indices[:2_000]
        validation = np.arange(len(pred), len(valid))
    else:
        fixed_train = rng.choice(train_indices, size=min(128, len(train_indices)), replace=False)
        validation = np.arange(len(valid))
    train_hints, validation_hints = (
        load_cnn_hints(train, valid, pred, cnn_oof, cnn_validation)
        if cnn_oof is not None else (None, None)
    )
    labels = valid.label.iloc[validation].to_numpy()

    output = run_directory(output_root, run_id, "qwen_lora")
    repo = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    signature = dict(mode="lora", commit=commit, probe=str(probe.resolve()), style=style,
                     probe_hash=sha256(probe / "predictions.parquet"),
                     max_train=max_train, peft=peft.__version__)
    if grid:
        signature.update(mode="lora_grid", ranked_valid_sha256=sha256(ranked_valid),
                         lr=lr, rank=rank, seed=seed,
                         source_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                                        ("qwen_eval.py", "qwen_probe.py", "qwen_lora.py")})
    else:
        signature["epochs"] = epochs
    hint_settings = {}
    if cnn_oof is not None:
        hint_settings = dict(cnn_hint=CNN_HINT, cnn_oof_sha256=sha256(cnn_oof),
                             cnn_validation_sha256=sha256(cnn_validation))
        signature.update(hint_settings)
    check_signature(output, signature)
    summary_path = output / "summary.csv"
    if grid and summary_path.exists():
        raise ValueError("This run already reported on ranks 0–39. Use a new run ID for more training.")
    accumulation, decay = 16, 0.01
    (output / "settings.json").write_text(json.dumps({
        **settings, **hint_settings, "mode": "lora", "input_style": style, "probe_reference": str(probe.resolve()),
        "code_commit": commit,
        "code_dirty": bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "peft": peft.__version__,
        "epochs": epochs, "train_rows": len(train_indices), "train_rows_requested": max_train,
        "learning_rate": lr, "batch_size": 1, "gradient_accumulation": accumulation,
        "train_eval_rows": len(fixed_train), "optimizer": "AdamW", "weight_decay": decay,
        "lora_rank": rank, "lora_alpha": 2 * rank, "lora_dropout": 0.05, "lora_targets": targets,
        "checkpoint_interval_optimizer_steps": 8,
        "embedding": None, "seed": seed,
        **({"selection_rows": len(validation), "report_rows": len(pred),
            "ranked_validation": str(ranked_valid.resolve())} if grid else {}),
    }, indent=2) + "\n")
    (output / "preprocessing.json").write_text(json.dumps(prep, indent=2) + "\n")
    train.iloc[train_indices][KEYS + ["label"]].to_parquet(output / "train_keys.parquet", index=False)
    train.iloc[fixed_train][KEYS + ["label"]].to_parquet(output / "train_eval_keys.parquet", index=False)
    total = sum(p.numel() for p in model.parameters())
    parameters = [p for p in model.parameters() if p.requires_grad]
    pd.DataFrame([dict(input_style=style, total=total, trainable=sum(p.numel() for p in parameters))]).to_csv(
        output / "network_parameters.csv", index=False,
    )
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=decay)
    train_y = torch.tensor(train.label.tolist(), device=model.device, dtype=torch.float32)
    history, best, first_epoch, resume_offset, cumulative = [], float("inf"), 1, 0, 0.0
    checkpoint = output / "last.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        first_epoch, resume_offset, cumulative = state["epoch"], state["offset"], state["cumulative"]
        history, best = state["history"], state["best"]
        print(f"Resuming epoch {first_epoch}, after {resume_offset:,} rows", flush=True)
    if grid and (epochs < len(history) or (first_epoch > epochs and resume_offset)):
        raise ValueError("Epoch budget cannot be lower than existing progress")
    if grid and finalize and not (first_epoch == epochs + 1 and resume_offset == 0):
        raise ValueError("Complete the chosen training run before final reporting")
    table = pd.read_csv(output / "summary.csv") if (output / "summary.csv").exists() else None

    def save_progress(epoch, offset, loss):
        atomic_save(dict(adapter=get_peft_model_state_dict(model), optimizer=optimizer.state_dict(),
                         epoch=epoch, offset=offset, cumulative=loss, history=history, best=best,
                         torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), checkpoint)

    print(f"Saving {style} LoRA results to {output}", flush=True)
    for epoch in range(first_epoch, epochs + 1):
        start = time.perf_counter()
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(train_indices)
        for offset in range(resume_offset, len(order), accumulation):
            group = order[offset:offset + accumulation]
            optimizer.zero_grad(set_to_none=True)
            for i in group:
                logit = example_logit(model, processor, style, data["train"], i, ids, bool(shared_train), train_hints)
                loss = F.binary_cross_entropy_with_logits(logit, train_y[i])
                (loss / len(group)).backward()
                cumulative += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            seen = offset + len(group)
            if seen % (8 * accumulation) == 0 or seen == len(order):
                save_progress(epoch, seen, cumulative)
            if offset % (8 * accumulation) == 0 or seen == len(order):
                print(f"Epoch {epoch}: {seen}/{len(order)} train rows, loss={cumulative / seen:.4f}", flush=True)
        train_eval, _ = evaluate(model, processor, style, data["train"], fixed_train, ids, bool(shared_train), train_hints)
        val_loss, logits = evaluate(model, processor, style, data["validation"], validation, ids, bool(shared_train), validation_hints)
        if not torch.isfinite(logits).all() or not np.isfinite(train_eval):
            raise RuntimeError(f"Non-finite loss or logits at epoch {epoch}")
        auc = float(roc_auc_score(labels, logits))
        history.append(dict(epoch=epoch, train_loss=cumulative / len(order), train_eval_loss=train_eval,
                            val_log_loss=val_loss, val_auc=auc, learning_rate=lr,
                            seconds=time.perf_counter() - start))
        if grid:
            scores = valid.iloc[validation][KEYS + ["decision_date", "label"]].copy()
            scores["rank_in_day"] = selection.rank_in_day.to_numpy()
            if validation_hints is not None:
                scores["cnn_hint_probability"] = validation_hints[validation]
            scores["logit"] = logits.numpy()
            scores["probability"] = logits.sigmoid().numpy()
            scores.to_parquet(output / f"selection_epoch_{epoch:02d}.parquet", index=False)
            history[-1].update(selection_log_loss=history[-1].pop("val_log_loss"),
                               selection_auc=history[-1].pop("val_auc"),
                               selection_brier=brier_score_loss(labels, scores["probability"]))
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        model.save_pretrained(output / "last_adapter")
        if grid and val_loss < best:
            best = val_loss
            atomic_save(dict(adapter=get_peft_model_state_dict(model), epoch=epoch),
                        output / "best_selection.pt")
            model.save_pretrained(output / "best_adapter")
        if not grid and val_loss < best:
            best = val_loss
            model.save_pretrained(output / "best_adapter")
            probability = logits.sigmoid().numpy()
            pred[f"{style}_lora_logit"] = logits.numpy()
            pred[f"{style}_lora_probability"] = probability
            pred.to_parquet(output / "predictions.parquet", index=False)
            result = []
            for method, scores in (
                ("zero_shot", pred[f"{style}_prob_yes"]),
                ("probe", pred[f"{style}_probe_probability"]),
                ("lora", probability),
                *([("cnn", pred[f"{style}_cnn_probability"])] if shared_train else []),
            ):
                result.append(dict(input_style=style, mode=method, rows=len(pred),
                                   auc=roc_auc_score(labels, scores),
                                   log_loss=log_loss(labels, scores, labels=[0, 1]),
                                   brier=brier_score_loss(labels, scores),
                                   best_epoch=epoch if method == "lora" else None))
            table = pd.DataFrame(result)
            table.to_csv(output / "summary.csv", index=False)
        save_progress(epoch + 1, 0, 0.0)
        resume_offset, cumulative = 0, 0.0
        print(f"Epoch {epoch}: train eval loss={train_eval:.4f}, val loss={val_loss:.4f}, val AUC={auc:.4f}")
    if grid:
        history_table = pd.DataFrame(history)
        plot_grid_history(history_table, output)
        print(history_table.to_string(index=False))
        if not finalize:
            print("Selection complete. Reporting rows have not been scored:", output)
            return pd.DataFrame(history)
        selected = torch.load(output / "best_selection.pt", map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, selected["adapter"])
        _, logits = evaluate(model, processor, style, data["validation"], np.arange(len(pred)), ids, True, validation_hints)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite final reporting logits")
        pred[f"{style}_lora_logit"] = logits.numpy()
        pred[f"{style}_lora_probability"] = logits.sigmoid().numpy()
        if validation_hints is not None:
            pred["cnn_hint_probability"] = validation_hints[:len(pred)]
        pred.to_parquet(output / "predictions.parquet", index=False)
        labels = pred.label.to_numpy()
        table = pd.DataFrame([
            dict(input_style=style, mode=method, rows=len(pred), auc=roc_auc_score(labels, scores),
                 log_loss=log_loss(labels, scores, labels=[0, 1]), brier=brier_score_loss(labels, scores),
                 best_epoch=selected["epoch"] if method == "lora" else None)
            for method, scores in (
                ("zero_shot", pred[f"{style}_prob_yes"]), ("probe", pred[f"{style}_probe_probability"]),
                ("lora", pred[f"{style}_lora_probability"]), ("cnn", pred[f"{style}_cnn_probability"]),
            )
        ])
        temporary_summary = summary_path.with_suffix(".tmp")
        table.to_csv(temporary_summary, index=False)
        temporary_summary.replace(summary_path)
        print(table.to_string(index=False))
        return table

    (output / "takeaways.md").write_text(
        "# Qwen LoRA validation pilot\n\n"
        "LoRA adapters were selected on validation log loss. Summary metrics use the "
        "same validation windows for zero-shot, probe and LoRA. No held-out test was run.\n"
    )
    print(table.to_string(index=False))
    print("Saved:", output)
    return table


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run the shared Qwen LoRA ablation")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lora-reference", type=Path, required=True)
    parser.add_argument("--ranked-validation", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--lora-style", choices=("6b", "6d"), default="6b")
    parser.add_argument("--lora-epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--cnn-oof-train", type=Path)
    parser.add_argument("--cnn-validation", type=Path)
    args = parser.parse_args()
    run_lora(args.prepared, args.bundle, args.output, args.lora_reference,
             style=args.lora_style, epochs=args.lora_epochs, run_id=args.run_id,
             ranked_valid=args.ranked_validation, lr=args.learning_rate, rank=args.rank,
             seed_override=args.seed, finalize=args.finalize,
             cnn_oof=args.cnn_oof_train, cnn_validation=args.cnn_validation)


if __name__ == "__main__":
    main()
