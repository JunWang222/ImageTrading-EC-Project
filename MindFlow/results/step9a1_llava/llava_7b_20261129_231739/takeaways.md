# Step 9a1, llava-hf/llava-onevision-qwen2-7b-ov-hf

9,640 evaluation rows on 241 days of 2023; probes trained on 2,000 rows. 8,030,807,584 parameters, torch.bfloat16, NVIDIA A100-SXM4-40GB, canvas `tiles`.

- pure_pure_all (reference): AUC 0.6825, log loss 0.6299
- final (reference): AUC 0.6800, log loss 0.6329
- hgb_tab43 (reference): AUC 0.6850, log loss 0.6299
- **6d style: pure_all picture alone** (0.19 s per row, 2337 tokens):
  - zero-shot: AUC 0.4651, log loss 0.6986; vs pure_pure_all: AUC -0.2174 [-0.2396, -0.1956] worse, log loss +0.0687 [+0.0597, +0.0798] worse
  - zero-shot, recalibrated on training rows: AUC 0.5349, log loss 0.6915; vs pure_pure_all: AUC -0.1477 [-0.1614, -0.1330] worse, log loss +0.0616 [+0.0528, +0.0697] worse
  - probe (logistic regression, C by CV on training days): AUC 0.6470, log loss 0.6595; vs pure_pure_all: AUC -0.0355 [-0.0435, -0.0270] worse, log loss +0.0296 [+0.0241, +0.0347] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows): AUC 0.6350, log loss 0.6735; vs pure_pure_all: AUC -0.0475 [-0.0563, -0.0390] worse, log loss +0.0436 [+0.0371, +0.0501] worse
- **6b style: picture + 43 numbers as text** (0.19 s per row, 2201 tokens):
  - zero-shot: AUC 0.5080, log loss 0.7025; vs final: AUC -0.1720 [-0.1895, -0.1522] worse, log loss +0.0696 [+0.0598, +0.0793] worse
  - zero-shot, recalibrated on training rows: AUC 0.5080, log loss 0.6939; vs final: AUC -0.1720 [-0.1895, -0.1522] worse, log loss +0.0610 [+0.0519, +0.0700] worse
  - probe (logistic regression, C by CV on training days): AUC 0.6414, log loss 0.6631; vs final: AUC -0.0386 [-0.0493, -0.0300] worse, log loss +0.0302 [+0.0245, +0.0368] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows): AUC 0.6068, log loss 0.6792; vs final: AUC -0.0732 [-0.0867, -0.0613] worse, log loss +0.0463 [+0.0388, +0.0548] worse

`probe_9a2` keeps the epoch with the lowest log loss on the evaluation rows (Step 9a2's rule), so it is slightly optimistic; `probe` chooses nothing on them. Validation 2023 only; no test rows were read.
