# Step 9a1, llava-hf/llava-onevision-qwen2-0.5b-ov-hf

9,640 evaluation rows on 241 days of 2023; probes trained on 2,000 rows. 893,675,552 parameters, torch.float16, Tesla T4, canvas `tiles`.

- pure_pure_all (reference): AUC 0.6825, log loss 0.6299
- final (reference): AUC 0.6800, log loss 0.6329
- hgb_tab43 (reference): AUC 0.6850, log loss 0.6299
- **6d style: pure_all picture alone** (0.30 s per row, 2337 tokens):
  - zero-shot: AUC 0.4840, log loss 0.8040; vs pure_pure_all: AUC -0.1986 [-0.2173, -0.1794] worse, log loss +0.1742 [+0.1580, +0.1903] worse
  - zero-shot, recalibrated on training rows: AUC 0.5160, log loss 0.6935; vs pure_pure_all: AUC -0.1665 [-0.1838, -0.1492] worse, log loss +0.0637 [+0.0544, +0.0725] worse
  - probe (logistic regression, C by CV on training days): AUC 0.6511, log loss 0.6549; vs pure_pure_all: AUC -0.0314 [-0.0423, -0.0228] worse, log loss +0.0250 [+0.0194, +0.0316] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows): AUC 0.6432, log loss 0.6603; vs pure_pure_all: AUC -0.0393 [-0.0496, -0.0304] worse, log loss +0.0304 [+0.0249, +0.0367] worse
- **6b style: picture + 43 numbers as text** (0.29 s per row, 2201 tokens):
  - zero-shot: AUC 0.4866, log loss 0.8070; vs final: AUC -0.1933 [-0.2127, -0.1729] worse, log loss +0.1741 [+0.1586, +0.1888] worse
  - zero-shot, recalibrated on training rows: AUC 0.4866, log loss 0.6936; vs final: AUC -0.1933 [-0.2127, -0.1729] worse, log loss +0.0607 [+0.0518, +0.0699] worse
  - probe (logistic regression, C by CV on training days): AUC 0.6414, log loss 0.6605; vs final: AUC -0.0386 [-0.0488, -0.0283] worse, log loss +0.0276 [+0.0209, +0.0341] worse
  - probe (Step 9a2's head: best epoch on the evaluation rows): AUC 0.6337, log loss 0.6670; vs final: AUC -0.0462 [-0.0572, -0.0348] worse, log loss +0.0341 [+0.0269, +0.0414] worse

`probe_9a2` keeps the epoch with the lowest log loss on the evaluation rows (Step 9a2's rule), so it is slightly optimistic; `probe` chooses nothing on them. Validation 2023 only; no test rows were read.
