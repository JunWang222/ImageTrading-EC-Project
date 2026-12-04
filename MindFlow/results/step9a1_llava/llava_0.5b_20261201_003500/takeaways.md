# Step 9a1, llava-hf/llava-onevision-qwen2-0.5b-ov-hf

9,640 evaluation rows on 241 days of 2023; probes trained on 2,000 / 10,000 / 50,000 rows. 893,675,552 parameters, torch.bfloat16, NVIDIA A100-SXM4-40GB, canvas `tiles`.

- pure_pure_all (reference): AUC 0.6825, log loss 0.6299
- final (reference): AUC 0.6800, log loss 0.6329
- hgb_tab43 (reference): AUC 0.6850, log loss 0.6299
- **6d style: pure_all picture alone** (0.04 s per row, 2337 tokens):
  - zero-shot: AUC 0.4854, log loss 0.8055; vs pure_pure_all: AUC -0.1971 [-0.2151, -0.1785] worse, log loss +0.1756 [+0.1599, +0.1917] worse
  - zero-shot, recalibrated on training rows (2,000 training rows): AUC 0.5146, log loss 0.6928; vs pure_pure_all: AUC -0.1680 [-0.1851, -0.1506] worse, log loss +0.0629 [+0.0540, +0.0715] worse
  - probe (logistic regression, C by CV on training days) (2,000 training rows): AUC 0.6365, log loss 0.6632; vs pure_pure_all: AUC -0.0461 [-0.0576, -0.0363] worse, log loss +0.0334 [+0.0270, +0.0400] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (2,000 training rows): AUC 0.6295, log loss 0.6732; vs pure_pure_all: AUC -0.0531 [-0.0645, -0.0426] worse, log loss +0.0434 [+0.0366, +0.0514] worse
  - zero-shot, recalibrated on training rows (10,000 training rows): AUC 0.5146, log loss 0.6912; vs pure_pure_all: AUC -0.1680 [-0.1851, -0.1506] worse, log loss +0.0613 [+0.0528, +0.0700] worse
  - probe (logistic regression, C by CV on training days) (10,000 training rows): AUC 0.6475, log loss 0.6563; vs pure_pure_all: AUC -0.0350 [-0.0452, -0.0260] worse, log loss +0.0265 [+0.0207, +0.0330] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (10,000 training rows): AUC 0.6422, log loss 0.6647; vs pure_pure_all: AUC -0.0404 [-0.0509, -0.0306] worse, log loss +0.0348 [+0.0289, +0.0420] worse
  - zero-shot, recalibrated on training rows (50,000 training rows): AUC 0.5146, log loss 0.6923; vs pure_pure_all: AUC -0.1680 [-0.1851, -0.1506] worse, log loss +0.0624 [+0.0535, +0.0710] worse
  - probe (logistic regression, C by CV on training days) (50,000 training rows): AUC 0.6512, log loss 0.6534; vs pure_pure_all: AUC -0.0314 [-0.0390, -0.0235] worse, log loss +0.0235 [+0.0182, +0.0289] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (50,000 training rows): AUC 0.6431, log loss 0.6639; vs pure_pure_all: AUC -0.0395 [-0.0487, -0.0310] worse, log loss +0.0340 [+0.0281, +0.0401] worse
- **6b style: picture + 43 numbers as text** (0.04 s per row, 2201 tokens):
  - zero-shot: AUC 0.4940, log loss 0.8097; vs final: AUC -0.1860 [-0.2050, -0.1674] worse, log loss +0.1768 [+0.1610, +0.1917] worse
  - zero-shot, recalibrated on training rows (2,000 training rows): AUC 0.4940, log loss 0.6934; vs final: AUC -0.1860 [-0.2050, -0.1674] worse, log loss +0.0605 [+0.0517, +0.0697] worse
  - probe (logistic regression, C by CV on training days) (2,000 training rows): AUC 0.6357, log loss 0.6640; vs final: AUC -0.0443 [-0.0551, -0.0327] worse, log loss +0.0310 [+0.0247, +0.0383] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (2,000 training rows): AUC 0.6243, log loss 0.6724; vs final: AUC -0.0556 [-0.0673, -0.0434] worse, log loss +0.0395 [+0.0321, +0.0471] worse
  - zero-shot, recalibrated on training rows (10,000 training rows): AUC 0.4940, log loss 0.6918; vs final: AUC -0.1860 [-0.2050, -0.1674] worse, log loss +0.0589 [+0.0506, +0.0678] worse
  - probe (logistic regression, C by CV on training days) (10,000 training rows): AUC 0.6506, log loss 0.6565; vs final: AUC -0.0294 [-0.0390, -0.0196] worse, log loss +0.0236 [+0.0179, +0.0295] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (10,000 training rows): AUC 0.6479, log loss 0.6618; vs final: AUC -0.0321 [-0.0420, -0.0212] worse, log loss +0.0289 [+0.0226, +0.0353] worse
  - zero-shot, recalibrated on training rows (50,000 training rows): AUC 0.4940, log loss 0.6928; vs final: AUC -0.1860 [-0.2050, -0.1674] worse, log loss +0.0599 [+0.0511, +0.0688] worse
  - probe (logistic regression, C by CV on training days) (50,000 training rows): AUC 0.6595, log loss 0.6514; vs final: AUC -0.0205 [-0.0280, -0.0119] worse, log loss +0.0185 [+0.0137, +0.0232] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows) (50,000 training rows): AUC 0.6527, log loss 0.6577; vs final: AUC -0.0273 [-0.0351, -0.0189] worse, log loss +0.0248 [+0.0199, +0.0298] worse

`probe_9a2` keeps the epoch with the lowest log loss on the evaluation rows (Step 9a2's rule), so it is slightly optimistic; `probe` chooses nothing on them. Validation 2023 only; no test rows were read.
