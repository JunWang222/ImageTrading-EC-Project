# Step 9a1, llava-hf/llava-onevision-qwen2-7b-ov-hf

9,640 evaluation rows on 241 days of 2023; probes trained on 2,000 / 10,000 / 50,000 rows. 8,030,807,584 parameters, torch.bfloat16, NVIDIA A100-SXM4-40GB, canvas `tiles`.

- pure_pure_all (reference): AUC 0.6825, log loss 0.6299
- final (reference): AUC 0.6800, log loss 0.6329
- hgb_tab43 (reference): AUC 0.6850, log loss 0.6299
- **6d style: pure_all picture alone** (0.19 s per row, 2337 tokens):
  - zero-shot: AUC 0.4651, log loss 0.6986; vs pure_pure_all: AUC -0.2174 [-0.2396, -0.1956] worse, log loss +0.0687 [+0.0597, +0.0798] worse
  - zero-shot, recalibrated on training rows (2,000 training rows): AUC 0.5349, log loss 0.6915; vs pure_pure_all: AUC -0.1477 [-0.1614, -0.1330] worse, log loss +0.0616 [+0.0528, +0.0697] worse
  - probe (logistic regression, C by CV on training days) (2,000 training rows): AUC 0.6470, log loss 0.6595; vs pure_pure_all: AUC -0.0355 [-0.0435, -0.0270] worse, log loss +0.0297 [+0.0242, +0.0348] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (2,000 training rows): AUC 0.6350, log loss 0.6735; vs pure_pure_all: AUC -0.0475 [-0.0563, -0.0390] worse, log loss +0.0436 [+0.0371, +0.0501] worse
  - zero-shot, recalibrated on training rows (10,000 training rows): AUC 0.5349, log loss 0.6897; vs pure_pure_all: AUC -0.1477 [-0.1614, -0.1330] worse, log loss +0.0598 [+0.0511, +0.0679] worse
  - probe (logistic regression, C by CV on training days) (10,000 training rows): AUC 0.6590, log loss 0.6488; vs pure_pure_all: AUC -0.0235 [-0.0303, -0.0160] worse, log loss +0.0190 [+0.0144, +0.0231] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (10,000 training rows): AUC 0.6459, log loss 0.6624; vs pure_pure_all: AUC -0.0366 [-0.0451, -0.0275] worse, log loss +0.0325 [+0.0269, +0.0379] worse
  - zero-shot, recalibrated on training rows (50,000 training rows): AUC 0.5349, log loss 0.6907; vs pure_pure_all: AUC -0.1477 [-0.1614, -0.1330] worse, log loss +0.0609 [+0.0522, +0.0688] worse
  - probe (logistic regression, C by CV on training days) (50,000 training rows): AUC 0.6671, log loss 0.6427; vs pure_pure_all: AUC -0.0154 [-0.0222, -0.0086] worse, log loss +0.0128 [+0.0088, +0.0168] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (50,000 training rows): AUC 0.6382, log loss 0.6728; vs pure_pure_all: AUC -0.0443 [-0.0541, -0.0342] worse, log loss +0.0429 [+0.0365, +0.0490] worse
- **6b style: picture + 43 numbers as text** (0.19 s per row, 2201 tokens):
  - zero-shot: AUC 0.5080, log loss 0.7025; vs final: AUC -0.1720 [-0.1895, -0.1522] worse, log loss +0.0696 [+0.0598, +0.0793] worse
  - zero-shot, recalibrated on training rows (2,000 training rows): AUC 0.5080, log loss 0.6939; vs final: AUC -0.1720 [-0.1895, -0.1522] worse, log loss +0.0610 [+0.0519, +0.0700] worse
  - probe (logistic regression, C by CV on training days) (2,000 training rows): AUC 0.6413, log loss 0.6631; vs final: AUC -0.0386 [-0.0493, -0.0301] worse, log loss +0.0302 [+0.0245, +0.0368] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (2,000 training rows): AUC 0.6068, log loss 0.6792; vs final: AUC -0.0732 [-0.0867, -0.0613] worse, log loss +0.0463 [+0.0388, +0.0548] worse
  - zero-shot, recalibrated on training rows (10,000 training rows): AUC 0.5080, log loss 0.6918; vs final: AUC -0.1720 [-0.1895, -0.1522] worse, log loss +0.0588 [+0.0501, +0.0677] worse
  - probe (logistic regression, C by CV on training days) (10,000 training rows): AUC 0.6571, log loss 0.6529; vs final: AUC -0.0229 [-0.0313, -0.0153] worse, log loss +0.0200 [+0.0148, +0.0257] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (10,000 training rows): AUC 0.6380, log loss 0.6731; vs final: AUC -0.0420 [-0.0516, -0.0330] worse, log loss +0.0402 [+0.0332, +0.0472] worse
  - zero-shot, recalibrated on training rows (50,000 training rows): AUC 0.5080, log loss 0.6929; vs final: AUC -0.1720 [-0.1895, -0.1522] worse, log loss +0.0600 [+0.0510, +0.0688] worse
  - probe (logistic regression, C by CV on training days) (50,000 training rows): AUC 0.6657, log loss 0.6469; vs final: AUC -0.0143 [-0.0210, -0.0075] worse, log loss +0.0140 [+0.0099, +0.0181] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (50,000 training rows): AUC 0.6578, log loss 0.6634; vs final: AUC -0.0221 [-0.0287, -0.0148] worse, log loss +0.0305 [+0.0251, +0.0359] worse

`probe_9a2` keeps the epoch with the lowest log loss on the evaluation rows (Step 9a2's rule), so it is slightly optimistic; `probe` chooses nothing on them. Validation 2023 only; no test rows were read.
