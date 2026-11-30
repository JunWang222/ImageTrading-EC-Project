"""Step 9a1: LLaVA-OneVision on the shared Step 9a rows (zero-shot and frozen-feature probe).

The comparison is Step 9a2's (Qwen, `qwen_eval.py`), with another model:

  task      is the next 5-minute absolute return above the stock's training median (cell vol_h1)?
  rows      runs/step9a_shared/: evaluation rows `rank_in_day < 40`, training rows `order < N`
  inputs    6d style: the `pure_all` picture alone; 6b style: Step 6b's picture + the 43 standardised numbers as text
  prompt    Step 9a2's legend, number format and question, imported from `qwen_eval` (not copied)
  score     sigmoid(logit of "A" - logit of "B") at the first answer position

What differs from Step 9a2, and why:

  one pass  the answer logits and the probe's embedding (final hidden state at the answer position) come from the
            same forward pass, so the evaluation rows are read once
  batches   rows are scored in batches (left padding); Step 9a2 scores one row at a time
  canvas    LLaVA-OneVision cuts a picture into 384x384 tiles and resizes it to fit them. `canvas` pads the picture
            with black to whole tiles instead, so each tile is an exact copy of the picture: the one-pixel marks
            (session-open line, open / close ticks) reach the vision encoder unchanged. `canvas="raw"` hands the
            picture to the processor as it is (resized 1.64x, bicubic) for comparison.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

import final_model as fm
import indicator_cnn as ic
import pure_image as pi
import regime as rg
from qwen_eval import LEGEND, QUESTION, answer_ids, evaluation_prompt

__version__ = "2026-11-30.1"

MODELS = {"0.5b": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "7b": "llava-hf/llava-onevision-qwen2-7b-ov-hf"}
STYLES = ("6d", "6b")
STYLE_LABEL = {"6d": "6d style: pure_all picture alone", "6b": "6b style: picture + 43 numbers as text"}
CNN = {"6d": "pure_pure_all", "6b": "final"}          # the CNN each style is compared with (score_<name>)
TILE = 384
KEYS = ["security_index", "end_index"]
CHUNK = 128


# ----------------------------------------------------------------------------- inputs

def context(store, step6b_dir, step6d_dir):
    """What both input styles need from the original runs: every scale was fitted on training rows there."""
    fm.register()
    step6b_dir, step6d_dir = Path(step6b_dir), Path(step6d_dir)
    s6b = json.loads((step6b_dir / "settings.json").read_text())
    pre = json.loads((step6b_dir / "preprocessing.json").read_text())
    return dict(final=json.loads((step6b_dir / "final_choice.json").read_text())["final"],
                ewsd=tuple(pre["ewsd_log_scale"]), halflife=pre.get("halflife", s6b["settings"]["halflife"]),
                scaler=fm.scaler_from_state(pre["tab"]),
                scales={k: tuple(v) for k, v in json.loads((step6d_dir / "strip_scales.json").read_text()).items()},
                rv=rg.rv_tables(store, s6b["settings"]["min_bars"]))


def inputs(store, prepared, rows, ctx):
    """(43 standardised numbers, {"6b": chart dataset, "6d": chart dataset}) for `rows`, as Step 9a2 builds them."""
    rows = rows.reset_index(drop=True)
    raw = fm.numbers(store, rows, ctx["rv"])[1]
    numbers = pd.DataFrame(ctx["scaler"](raw), columns=ctx["scaler"].columns)
    charts = {"6b": ic.Charts(prepared, rows, ctx["final"], ctx["ewsd"], ctx["halflife"]),
              "6d": pi.PureCharts(prepared, rows, "pure_all", ctx["scales"], ctx["halflife"], store.market_close,
                                  pi.log_rv(raw), numbers.to_numpy())}
    return numbers, charts


def canvas(image, mode="tiles"):
    """A uint8 (H, W) picture as the RGB image handed to the processor.
    "tiles": padded with black (right and bottom) to whole 384-pixel tiles, so no pixel is resampled;
    "raw": the picture as it is (the processor resizes it to fit its tiles)."""
    a = np.asarray(image, np.uint8)
    if mode == "tiles":
        h, w = a.shape
        out = np.zeros((-(-h // TILE) * TILE, -(-w // TILE) * TILE), np.uint8)
        out[:h, :w] = a
        a = out
    else:
        assert mode == "raw", mode
    return Image.fromarray(a).convert("RGB")


def prompt(style, features):
    """Step 9a2's shared prompt (legend, standardised numbers for 6b, question)."""
    return evaluation_prompt(style, features, shared=True)


# ----------------------------------------------------------------------------- model

def gpu_dtype(device):
    """bfloat16 where the GPU has it natively (L4, A100); float16 on a T4; float32 on the CPU."""
    if device.type != "cuda":
        return torch.float32
    return torch.float16 if "T4" in torch.cuda.get_device_name() else torch.bfloat16


def load(model_id, device, revision="main", four_bit=False, tiny=False):
    """(model, processor). `four_bit`: NF4 weights (bitsandbytes), for the 7B model on a 16 GB GPU.
    `tiny`: the same architecture with random small weights (code check only; downloads the processor files)."""
    from transformers import AutoConfig, AutoProcessor, LlavaOnevisionForConditionalGeneration
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    processor.tokenizer.padding_side = "left"                 # the answer position is the last one in every row
    dtype = gpu_dtype(device)
    if tiny:
        cfg = AutoConfig.from_pretrained(model_id, revision=revision)
        small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)
        for k, v in small.items():
            setattr(cfg.vision_config, k, v)
            setattr(cfg.text_config, k, v)
        cfg.text_config.num_key_value_heads = 2
        torch.manual_seed(0)
        model = LlavaOnevisionForConditionalGeneration(cfg).to(device, dtype)
    elif four_bit:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=dtype)
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_id, revision=revision, quantization_config=q, device_map={"": 0}, low_cpu_mem_usage=True)
    else:
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=dtype, low_cpu_mem_usage=True).to(device)
    return model.eval().requires_grad_(False), processor


def encode(processor, images, prompts, device, dtype):
    chat = [processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}],
                                          tokenize=False, add_generation_prompt=True) for p in prompts]
    batch = processor(images=images, text=chat, return_tensors="pt", padding=True)
    return batch.to(device, dtype)                            # the dtype applies to the pixel values only


def answer(model, batch, ids):
    """(logit of A, logit of B, final hidden state) at the answer position, from one pass. The vocabulary
    head is applied to that position only (a full logits tensor would be 150k values per token)."""
    h = model.model(**batch, use_cache=False, return_dict=True).last_hidden_state[:, -1]
    z = model.lm_head(h)[:, ids].float()
    return z[:, 0], z[:, 1], h.float()


def parameters(model):
    return dict(total=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))


# ----------------------------------------------------------------------------- scoring (resumable)

@torch.inference_mode()
def score_rows(model, processor, style, rows, numbers, chart, folder, batch_size=8, mode="tiles", log=print):
    """Zero-shot logits and answer-position embeddings of `rows`, saved every 128 rows in `folder` (a restart
    continues after the last saved chunk). Returns (frame: logit_a, logit_b, prob, seconds, tokens; embeddings)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ids = answer_ids(processor.tokenizer)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    rows = rows.reset_index(drop=True)
    frames, vectors, t_start, new = [], [], time.perf_counter(), 0
    for start in range(0, len(rows), CHUNK):
        stop = min(start + CHUNK, len(rows))
        path, epath = folder / f"{start:07d}.parquet", folder / f"{start:07d}.npy"
        keys = rows.iloc[start:stop][KEYS + ["label"]].reset_index(drop=True)
        frame = pd.read_parquet(path) if path.exists() and epath.exists() else None
        if frame is not None and len(frame) < len(keys):       # the short last chunk of an earlier, smaller run:
            head = keys.iloc[:len(frame)]                      # the same rows must come first, then it is redone
            pd.testing.assert_frame_equal(frame[KEYS + ["label"]], head, check_dtype=False)
            frame = None
        if frame is not None:
            pd.testing.assert_frame_equal(frame[KEYS + ["label"]], keys, check_dtype=False)
            emb = np.load(epath)
        else:
            tick = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            a, b, emb, tokens = [], [], [], []
            for i in range(start, stop, batch_size):
                idx = range(i, min(i + batch_size, stop))
                batch = encode(processor, [canvas(chart.image(j), mode) for j in idx],
                               [prompt(style, numbers.iloc[j]) for j in idx], device, dtype)
                za, zb, h = answer(model, batch, ids)
                a.append(za.cpu()); b.append(zb.cpu()); emb.append(h.cpu())
                tokens += batch["attention_mask"].sum(1).tolist()
            a, b = torch.cat(a).numpy(), torch.cat(b).numpy()
            emb = torch.cat(emb).numpy().astype(np.float16)
            assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(emb).all(), "non-finite output"
            frame = keys.assign(logit_a=a, logit_b=b, prob=1.0 / (1.0 + np.exp(-(a.astype(np.float64) - b))),
                                tokens=tokens, chunk_seconds=time.perf_counter() - tick,
                                chunk_peak_gib=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0)
            tmp = epath.with_suffix(".tmp.npy")
            np.save(tmp, emb); tmp.replace(epath)
            tmp = path.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False); tmp.replace(path)            # written last: marks the chunk done
            new += stop - start
            if (start // CHUNK) % 5 == 0 or stop == len(rows):
                rate = new / (time.perf_counter() - t_start)
                log(f"  {style}: {stop:,}/{len(rows):,} rows, {rate:.2f} rows/s, "
                    f"about {(len(rows) - stop) / max(rate, 1e-9) / 60:.0f} min left")
        frames.append(frame); vectors.append(emb)
    return pd.concat(frames, ignore_index=True), np.concatenate(vectors).astype(np.float32)


# ----------------------------------------------------------------------------- probes on the frozen embeddings

def platt(z_train, y_train, z_eval):
    """Zero-shot scores recalibrated: a 2-parameter logistic fit of the label on (logit A - logit B), training
    rows only. It cannot change the order of the rows (AUC stays), only what the probabilities mean."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(z_train, np.float64)[:, None], y_train)
    return m.predict_proba(np.asarray(z_eval, np.float64)[:, None])[:, 1], dict(slope=float(m.coef_[0, 0]), intercept=float(m.intercept_[0]))


def _logistic(x, y, c, max_iter=500):
    """L2-regularised logistic regression by full-batch L-BFGS in float64 (tensors on any device). The objective is
    scikit-learn's `LogisticRegression(C=c)`, divided by C * n: mean log loss + |w|^2 / (2 C n), intercept free."""
    w = torch.zeros(x.shape[1], dtype=x.dtype, device=x.device, requires_grad=True)
    b = torch.zeros(1, dtype=x.dtype, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-7, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")
    k = 1.0 / (2.0 * c * len(x))

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + k * w.dot(w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def probe_cv(x_train, y_train, days_train, x_eval, cs=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0), folds=5, device=None):
    """Logistic regression on standardised embeddings; C chosen by cross-validation over training days.
    Nothing is chosen on the evaluation rows. Fitted on `device` (the GPU when there is one), so 50,000 rows of a
    3,584-wide embedding take seconds. Returns (probabilities, info)."""
    from sklearn.model_selection import GroupKFold
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)
    xt, yt, xe = f(x_train), f(y_train), f(x_eval)
    mean, std = xt.mean(0), xt.std(0, correction=0)
    std[~(std > 1e-6)] = 1.0
    xt, xe = (xt - mean) / std, (xe - mean) / std
    groups = pd.factorize(days_train)[0]
    folds = min(folds, len(np.unique(groups)))
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    cv = {}
    for c in cs:
        losses = []
        for a, b in GroupKFold(folds).split(np.zeros(len(groups)), None, groups):
            if len(np.unique(y_train[a])) < 2:
                continue
            a, b = torch.as_tensor(a, device=device), torch.as_tensor(b, device=device)
            w, w0 = _logistic(xt[a], yt[a], c)
            losses.append(float(bce(xt[b] @ w + w0, yt[b])))
        cv[c] = float(np.mean(losses))
    best = min(cv, key=cv.get)
    w, w0 = _logistic(xt, yt, best, max_iter=2000)
    return torch.sigmoid(xe @ w + w0).cpu().numpy(), dict(C=best, cv_log_loss=cv, parameters=int(xt.shape[1] + 1))


def probe_9a2(x_train, y_train, x_eval, y_eval, folder, seed=69, epochs=12, lr=1e-3):
    """Step 9a2's linear head, unchanged (`qwen_probe.fit_probe`): AdamW, 12 epochs, the epoch with the lowest
    log loss on the evaluation rows is kept. Returns (probabilities, info)."""
    from qwen_probe import fit_probe
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = lambda a: torch.tensor(np.asarray(a, np.float32))
    logits, n, loss = fit_probe(f(x_train), f(y_train), f(x_eval), f(y_eval), folder, seed, epochs, lr)
    hist = pd.read_csv(folder / "history.csv")
    return logits.sigmoid().numpy().astype(np.float64), dict(parameters=int(n), best_epoch=int(hist.val_log_loss.idxmin()) + 1,
                                                              epochs=epochs)


# ----------------------------------------------------------------------------- comparison (same rows, paired)

def _ll(y, p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def compare(pred, pairs, n_boot=300, seed=0):
    """One row per (model, reference): AUC, log loss, Brier, and model - reference for AUC and log loss with 95%
    intervals from resampling whole days (the same day draws for both, as in Steps 6 to 8)."""
    y = pred.label.to_numpy().astype(np.float64)
    codes, _ = pd.factorize(pred.decision_date)
    days = [np.flatnonzero(codes == d) for d in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([days[i] for i in rng.integers(0, len(days), len(days))]) for _ in range(n_boot)]
    cache = {}

    def boot(name):
        if name not in cache:
            s = pred[name].to_numpy(np.float64)
            cache[name] = (np.array([ic._auc(y[i], s[i]) for i in draws]), np.array([_ll(y[i], s[i]) for i in draws]))
        return cache[name]

    rows = []
    for name, ref in pairs:
        s = pred[name].to_numpy(np.float64)
        row = dict(model=name, rows=len(y), days=len(days), auc=ic._auc(y, s), log_loss=_ll(y, s),
                   brier=float(np.mean((s - y) ** 2)))
        if ref is not None:
            (a, l), (ra, rl) = boot(name), boot(ref)
            lo, hi = np.nanpercentile(a - ra, [2.5, 97.5])
            llo, lhi = np.nanpercentile(l - rl, [2.5, 97.5])
            r = pred[ref].to_numpy(np.float64)
            row.update(reference=ref, auc_diff=row["auc"] - ic._auc(y, r), auc_low=lo, auc_high=hi,
                       auc_verdict="better" if lo > 0 else "worse" if hi < 0 else "tied",
                       log_loss_diff=row["log_loss"] - _ll(y, r), ll_low=llo, ll_high=lhi,
                       ll_verdict="better" if lhi < 0 else "worse" if llo > 0 else "tied")
        rows.append(row)
    return pd.DataFrame(rows)
