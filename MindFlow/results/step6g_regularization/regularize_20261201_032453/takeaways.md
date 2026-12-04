Step 6d run pure_20261127_023749 (reference `pure_all`), Step 6b run final_20261125_222625.

- seed ensemble (6d + the seeds run): AUC 0.6898, log loss 0.6276
- pure_all, 6d rule (Adam, dropout 0.5): AUC 0.6894, log loss 0.6278
- Adam + L2 penalty 5e-4: AUC 0.6894, log loss 0.6278, generalization gap +0.0225, best epoch 3
- Adam + L1 penalty 1e-5: AUC 0.6894, log loss 0.6278, generalization gap +0.0211, best epoch 2
- AdamW, decoupled weight decay 10: AUC 0.6890, log loss 0.6279, generalization gap +0.0202, best epoch 2
- 6d rule, seed +1: AUC 0.6895, log loss 0.6283, generalization gap +0.0223, best epoch 2
- weight EMA (0.9995, warm-up), BN recomputed: AUC 0.6895, log loss 0.6284, generalization gap +0.0227, best epoch 2
- dropout 0.75: AUC 0.6890, log loss 0.6285, generalization gap +0.0195, best epoch 2
- HGB 43 (6b): AUC 0.6894, log loss 0.6287
- 6d rule, seed +2: AUC 0.6889, log loss 0.6287, generalization gap +0.0226, best epoch 2
- final model, image + numbers (6b): AUC 0.6881, log loss 0.6297

- vol_h1 weight EMA (0.9995, warm-up), BN recomputed vs pure_all (6d): AUC +0.0001 [-0.0002, +0.0005] -> tied; log loss +0.0006 [-0.0001, +0.0012] -> tied
- vol_h1 Adam + L2 penalty 5e-4 vs pure_all (6d): AUC +0.0001 [-0.0005, +0.0007] -> tied; log loss +0.0000 [-0.0005, +0.0005] -> tied
- vol_h1 Adam + L1 penalty 1e-5 vs pure_all (6d): AUC +0.0000 [-0.0000, +0.0000] -> tied; log loss +0.0000 [+0.0000, +0.0001] -> worse
- vol_h1 AdamW, decoupled weight decay 10 vs pure_all (6d): AUC -0.0003 [-0.0005, -0.0001] -> worse; log loss +0.0001 [-0.0000, +0.0002] -> tied
- vol_h1 dropout 0.75 vs pure_all (6d): AUC -0.0004 [-0.0007, -0.0001] -> worse; log loss +0.0007 [+0.0004, +0.0010] -> worse
- vol_h1 6d rule, seed +1 vs pure_all (6d): AUC +0.0001 [-0.0005, +0.0008] -> tied; log loss +0.0005 [-0.0002, +0.0012] -> tied
- vol_h1 6d rule, seed +2 vs pure_all (6d): AUC -0.0005 [-0.0013, +0.0003] -> tied; log loss +0.0009 [+0.0002, +0.0018] -> worse
- vol_h1 seed ensemble vs pure_all (6d): AUC +0.0005 [+0.0001, +0.0009] -> better; log loss -0.0002 [-0.0007, +0.0003] -> tied
- vol_h1 seed ensemble vs HGB 43: AUC +0.0004 [-0.0011, +0.0020] -> tied; log loss -0.0011 [-0.0020, -0.0001] -> better

How this run was finished: the variants were trained on an A100 (NYU HPC). The GPU jobs were cancelled about 20 minutes
into the CPU-only bootstrap, so sections 5-8 were rerun on a CPU node (`ALLOW_CPU=True`), which reached its 4-hour
limit inside section 6. `regularize_table.csv` and `checks.csv` are that job's output. Section 6 did not finish, so
`generalization_gap.csv` takes each variant's eval-mode log loss on the fixed 50,000-window training subset from its
`history.csv` at the kept epoch (the same model and subset section 6 scores, computed on the GPU during training).
Step 6d's `pure_all` never monitored that subset, so it has no gap. `epoch_losses.csv`, `learning_curves.png`,
`summary.csv` and this file were made afterwards with the notebook's code for sections 7 and 8.
