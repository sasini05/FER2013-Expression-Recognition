# Evidence log – Facial Expression Recognition Using Deep Learning

PUSL3123 Assessment 2. This log records the rules, decisions and results of the project in date order, so that the code, report and video can be checked against it.

## Conventions used in every entry

| Item | Value |
|---|---|
| Classes (labels 0–6) | angry, disgust, fear, happy, neutral, sad, surprise |
| Split | StratifiedGroupKFold, 7 folds, seed 42, groups = pixel hash; 24,608 training and 4,101 validation images |
| Split fingerprint | `7dee3c10197f`, recorded by every reported run |
| Normalisation | Mean 0.508443, standard deviation 0.254844 (training split only) |
| Seeds | 42, 43, 44; results are the mean ± sample standard deviation |
| Main metric | Validation macro-F1; accuracy is secondary |
| Test set | Listed by file name only until the final evaluation (E10) |

---

## E01 – Dataset inspection and validation split · 2026-12-17

- The training folder has 28,709 images, all readable, 48×48 and grayscale; 12 are nearly blank. The test folder has 7,178 files, which were listed but not opened.
- Inside the training folder, 2,271 images form 1,035 groups of identical pictures; 39 groups carry conflicting labels. All images are kept, and each group stays on one side of the split.
- The largest difference in class proportions between the two parts is 0.01 percentage points. Repeating the split gives identical files.
- Class imbalance: happy 7,215 images, disgust 436 (16.5 : 1). Disgust has 62 validation images.

Files: `splits/`, `results/tables/class_distribution.csv`, `notebooks/01_data_exploration.ipynb`.

## E02 – Earlier version of the split (not used for the reported results)

A first version of the split excluded 703 images found by a duplicate check. It was replaced on 2026-12-17 by the split in E01, which uses the provided folders exactly as given and opens no test image. All models were trained again on the new split. The old state is kept in the Git history under the tag `v1-excluded-split`.

| Model (old split, validation) | Macro-F1 |
|---|---|
| Baseline | 0.5274 ± 0.0023 |
| Augmentation | 0.5792 |
| Dropout | 0.5667 |
| Batch normalisation | 0.5330 |
| Cosine schedule | 0.5317 |
| Class weights | 0.4997 |

The same strategies helped most on both splits.

## E03 – Rules for the ablation study · [date the rules were fixed]

1. The main metric is validation macro-F1.
2. A "clear improvement" means that the worst seed of an experiment beats the best seed of the baseline.
3. The combined model contains every strategy with a clear improvement.
4. The selected model is the trained configuration with the highest mean validation macro-F1.
5. Every experiment trains for 40 epochs without early stopping; the best epoch is kept.

## E04 – Baseline CNN · [date]

Three blocks of convolution, ReLU and max-pooling (32, 64 and 128 filters), one fully connected layer of 256 units; 1,274,375 parameters; cross-entropy; Adam with learning rate 0.001; batch size 64. No regularisation.

| Validation metric | Baseline |
|---|---|
| Accuracy | 0.5458 ± 0.0042 |
| Macro precision | 0.5386 ± 0.0291 |
| Macro recall | 0.5046 ± 0.0121 |
| Macro-F1 | 0.5138 ± 0.0011 |

- Validation loss is lowest at epochs 3–4, and the final gap between training and validation accuracy is about 0.45: strong overfitting.
- Weakest classes: fear (F1 0.363), sad (0.424), angry (0.432). Most frequent errors: fear→sad 19.7%, neutral→sad 17.3%, angry→sad 17.2%.

Files: `results/tables/baseline_*`, notebook 03 Section 1.

## E05 – Ablation study E1–E7 · [date]

| Experiment | Change | Macro-F1 | Difference | Clear improvement |
|---|---|---|---|---|
| E3 | Augmentation (flip, rotation, shift, zoom) | 0.5703 ± 0.0095 | +0.057 | Yes |
| E2 | Dropout 0.25 / 0.5 | 0.5545 ± 0.0091 | +0.041 | Yes |
| E7 | Two convolutions per block | 0.5254 ± 0.0089 | +0.012 | Yes |
| E1 | Batch normalisation | 0.5241 ± 0.0098 | +0.010 | No |
| E5 | Cosine learning-rate schedule | 0.5224 ± 0.0071 | +0.009 | Yes |
| E6 | Doubled filters (64/128/256) | 0.5210 ± 0.0028 | +0.007 | Yes |
| E4 | Balanced class weights | 0.5127 ± 0.0083 | −0.001 | No |

**Decision (rule 3):** combine E2, E3, E5, E6 and E7.
**Limitation:** the baseline's seeds differ very little (standard deviation 0.001), so small effects pass rule 2 easily.

Files: `results/tables/ablation_*`.

## E06 – Combined model and leave-one-out · 2026-12-17

| Configuration | Macro-F1 | Accuracy |
|---|---|---|
| Without dropout (`final_no_dropout`) | 0.6087 ± 0.0068 | 0.6445 |
| Without augmentation | 0.5765 ± 0.0103 | 0.6116 |
| Without cosine schedule | 0.5298 ± 0.0076 | 0.6135 |
| All five changes (`final_model`) | 0.5222 ± 0.0080 | 0.6172 |
| Without extra width | 0.5189 ± 0.0107 | 0.6111 |
| Without extra depth | 0.4873 ± 0.0159 | 0.5903 |

- Dropout and augmentation together over-regularise: disgust and fear collapse whenever both are present.
- One interrupted run (`final_no_width`, seed 42) was restarted from epoch 1. Two Colab sessions were open at the same time for a short while, so all 18 run folders were checked with `scripts/check_run_integrity.py`; all passed.

**Decision (rule 4):** `final_no_dropout` is the best model of this stage.
Files: `results/tables/final_*`, `loo_*`, `selected_*`, `baseline_vs_selected*`.

## E07 – VGG-style architecture: design and rules · 2026-12-18

**Reasons.** `final_no_dropout` no longer overfits strongly (gap 0.06–0.09), so capacity is now the limit. Depth was the capacity change that mattered most. 2.36 million of its 3.5 million parameters sit in one fully connected layer. Dropout combined with augmentation over-regularised.

**Design.** Four blocks of two 3×3 convolutions (64, 128, 256 and 512 filters) with batch normalisation, global average pooling and one linear layer; 4,689,735 parameters.

| Configuration | Content |
|---|---|
| C0 | Standard augmentation, AdamW (learning rate 0.001, weight decay 0.01), cosine schedule with 3 warm-up epochs, label smoothing 0.1, 60 epochs |
| C1 | C0 + dropout 0.3 before the last layer |
| C2 | C0 + square-root class weights |
| C3 | C0 + brightness and contrast changes + random erasing |

**Rules fixed before training**

- A. The best configuration is the one with the highest mean validation macro-F1 over the three seeds. A combination of C1–C3 is trained only if at least two of them clearly beat C0.
- B. It replaces `final_no_dropout` only if its worst seed beats 0.6152, the best seed of that model.
- C. An inference option is used only if it adds at least 0.005 macro-F1 to the single model and needs at most 25 ms per face on the app laptop.
- D. The displayed confidence uses temperature scaling fitted on the validation set.

## E08 – VGG-style models: results and selection · [date]

| Configuration | Macro-F1 (3 seeds) | Against baseline | Accuracy | Macro-F1 of the 3-seed ensemble |
|---|---|---|---|---|
| **C3** | **0.6664 ± 0.0065** | +0.153 | 0.6841 | 0.6841 |
| C0 | 0.6660 ± 0.0036 | +0.152 | 0.6841 | 0.6867 |
| C1 | 0.6657 ± 0.0023 | +0.152 | 0.6799 | 0.6876 |
| C2 | 0.6622 ± 0.0052 | +0.148 | 0.6791 | 0.6774 |

| Option for C3 | Macro-F1 | ms per face | Allowed (rule C) |
|---|---|---|---|
| Single model | 0.6664 | – | – |
| Single model + flip | 0.6758 | – | Yes, but the ensemble scores higher |
| **Ensemble of 3 seeds** | **0.6841** | 18.0 | Yes |
| Ensemble + flip | 0.6886 | 32.3 | No |

**Decision.** Rule A selects C3. Rule B: its worst seed (0.6602) beats 0.6152. Rule C selects the three-seed ensemble. None of C1–C3 clearly beats C0, so no combination was trained.
**Limitation.** C3, C0 and C1 are practically tied on validation: the differences are far smaller than the spread between seeds. The ensembles of C0 and C1 score slightly higher than C3's. Rule A compares single-model means, so the choice was not changed afterwards.

Files: `results/tables/stage5c_*`, notebook 03 Section 4.

## E09 – Final model frozen · 2026-12-20

| Checkpoint | SHA-256 |
|---|---|
| `c3_vggbn_robust_aug_seed42.pt` | `A0E3DCFBE3A592B1AD9D777A33A39B431626485C05276BEB2AC8F7DC53D7E6FD` |
| `c3_vggbn_robust_aug_seed43.pt` | `9688232797773645A070422EA8CB138B528135219FAE35FFF831A1EA9B89100E` |
| `c3_vggbn_robust_aug_seed44.pt` | `FC64FF4EAC642D1F1EC4371BF0BBBA1A6294C0AB809CC69A703EED7FE62C518C` |

- Temperature 0.97. The frozen files reproduce the validation scores: macro-F1 0.6841, accuracy 0.7010.
- On faces enlarged to 144×144 and reduced again, OpenCV's INTER_AREA agrees with the training resize on 94.5% of predictions (INTER_LINEAR: 88.3%), so the app uses INTER_AREA.

Files: `configs/deployment.yaml`, `results/tables/frozen_model_resize_parity.csv`; Git tag `v3-final-model`.

## E10 – Test evaluation, run once · 2026-12-20

**Plan fixed before running:** score the baseline (3 seeds), each C3 seed and the ensemble; 95% bootstrap confidence intervals (2,000 resamples); exact McNemar test; calibration; exact and near duplicates between the test and training folders; robustness to altered images. No result is used to change the model.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline (3 seeds) | 0.5634 ± 0.0028 | 0.5393 ± 0.0011 |
| C3, single models (3 seeds) | 0.6997 ± 0.0019 | 0.6859 ± 0.0104 |
| **Final model (ensemble)** | **0.7183** [0.7073, 0.7290] | **0.7094** [0.6940, 0.7230] |

- Gain over the baseline (seed 43): +0.152 accuracy [0.140, 0.163] and +0.171 macro-F1 [0.156, 0.187]. McNemar: 446 against 1,538 images, p ≈ 5 × 10⁻¹⁴⁰.
- Calibration error (ECE): 0.0215 before and 0.0203 after temperature scaling. 14.3% of the errors have a confidence of at least 0.80.
- Duplicates: 568 test images (7.9%) are exact copies of training images, and 28 of them carry a different label. Without them the final model scores 0.7006 / 0.6798 and the baseline 0.5390 / 0.4910.
- Recall per class: happy 0.90, surprise 0.84, neutral 0.71, disgust 0.68, angry 0.66, sad 0.62, fear 0.49. Most frequent errors by rate: fear→sad 19%, disgust→angry 19%, sad→neutral 17%.

| Macro-F1 on altered test images | Clean | Dark | Bright | Low contrast | Blur | Covered |
|---|---|---|---|---|---|---|
| C0 ensemble | 0.701 | 0.676 | 0.626 | 0.673 | 0.400 | 0.374 |
| C3 ensemble (final) | 0.709 | 0.707 | 0.688 | 0.691 | 0.470 | 0.568 |

Files: `results/test_evaluation.json`, `results/tables/test_*`, notebook 03 Section 6.

## E11 – Webcam application · 2026-12-20 to 2026-12-23

- **"Uncertain" threshold.** Rule: the lowest threshold from 0.30 to 0.95 (step 0.05) at which the labels shown are at least 80% correct on validation. Result: **0.55**. Labels are shown for 73.3% of the validation faces, and 80.3% of them are correct.
- **Setup check** (Windows 11, Python 3.12.10, PyTorch 2.15.0, OpenCV 4.14.0): checkpoints verified, 37.2 ms per face.
- **Speed changes.** Faces are detected on every second frame, predictions are smoothed over 0.5 s instead of 8 frames, and the number of CPU threads can be set. An optional YuNet detector was added; the default is OpenCV's Haar cascade. The model, its preprocessing and the threshold did not change.

| Setting (Lenovo T470, face in view, 2026-12-23) | Mean FPS | Minimum FPS |
|---|---|---|
| Detection on every frame, 8-frame smoothing (run 1) | 11.9 | 8.8 |
| Same setting (run 2) | 11.9 | 9.0 |
| **Detection on every second frame, 0.5 s smoothing** | **14.1** | 10.4 |
| Same, with 4 threads | 14.1 | 11.4 |

**Decision:** keep detection on every second frame and 0.5 s smoothing (+18% frame rate), with PyTorch's default number of threads.

## E12 – Component analysis of the final model: rules · [date the rules were written down]

**Purpose.** C3 differs from the baseline in several ways at once. This analysis measures what each one contributes.

- **Part A** adds one component of C3 to the baseline (all other settings as the baseline). New: E8–E13. E1, E3, E5 and E7 are used again.
- **Part B** removes one component from C3 (all other settings as C3). C0 serves as C3 without robust augmentation.
- Validation data only, seeds 42, 43 and 44. No test evaluation.

**Rules**

1. Part A uses the same definition of a clear improvement as E03.
2. A component *contributes* if C3's worst seed beats the best seed of the version without it.
3. C3 stays the final model unless a version of Part B clearly beats it.

## E13 – Component analysis: results · 2026-12-24

All runs passed the integrity check: 30 of 30 (`e*`) and 27 of 27 (`c3_*`).

**Part A – one component added to the baseline (0.5138 ± 0.0011)**

| Experiment | Component | Macro-F1 | Difference | Clear improvement |
|---|---|---|---|---|
| E3 | Standard augmentation | 0.5703 ± 0.0095 | +0.057 | Yes |
| E11 | Robust augmentation | 0.5636 ± 0.0028 | +0.050 | Yes |
| E13 | 60 epochs | 0.5256 ± 0.0052 | +0.012 | Yes |
| E7 | Two convolutions per block | 0.5254 ± 0.0089 | +0.012 | Yes |
| E1 | Batch normalisation | 0.5241 ± 0.0098 | +0.010 | No |
| E5 | Cosine schedule | 0.5224 ± 0.0071 | +0.009 | Yes |
| E9 | AdamW with weight decay 0.01 | 0.5223 ± 0.0046 | +0.009 | Yes |
| E12 | Four blocks, 64–512 filters | 0.5210 ± 0.0100 | +0.007 | No |
| E10 | Label smoothing 0.1 | 0.5118 ± 0.0024 | −0.002 | No |
| E8 | Global average pooling | 0.5008 ± 0.0074 | −0.013 | No |

**Part B – one component removed from C3 (0.6664; seeds 0.6658, 0.6731, 0.6602)**

| Removed | Macro-F1 | Seed range | Difference | Contributes |
|---|---|---|---|---|
| Network size (3 blocks, 32–128 filters) | 0.6125 | 0.6079–0.6150 | −0.054 | Yes |
| Depth (1 convolution per block) | 0.6291 | 0.6256–0.6333 | −0.037 | Yes |
| Batch normalisation | 0.6362 | 0.6288–0.6419 | −0.030 | Yes |
| Cosine schedule and warm-up | 0.6570 | 0.6535–0.6602 | −0.009 | No (tie) |
| 60 epochs (40 instead) | 0.6591 | 0.6512–0.6659 | −0.007 | No |
| Global average pooling (FC-256 instead) | 0.6597 | 0.6485–0.6655 | −0.007 | No |
| Label smoothing | 0.6609 | 0.6576–0.6654 | −0.006 | No |
| Robust augmentation (C0) | 0.6659 | 0.6622–0.6693 | −0.0004 | No |
| Weight decay (Adam instead of AdamW) | 0.6701 | 0.6684–0.6713 | +0.004 | No |

**Decision (rule 3):** no version clearly beats C3. The closest, without weight decay, has a worst seed of 0.6684 against C3's best of 0.6731. C3 remains the final model; nothing was frozen or tested again.

**Findings**

- Network size, depth and batch normalisation explain most of C3's advantage. Batch normalisation and the larger network were not clear improvements on the small baseline, so they work mainly in combination.
- The other components change macro-F1 by less than 0.01, which three seeds cannot separate from noise.
- Robust augmentation gives no gain on clean validation images. Its benefit is robustness (E10).

Files: `results/tables/stage5d_*`, notebook 03 Section 5.

## E14 – Speed of the app on each laptop · [date]

| Member | Laptop and CPU cores | Operating system | Fastest threads | Model, ms per face | Detection, ms per frame | Check |
|---|---|---|---|---|---|---|
| Sasini | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Hesara | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Visha | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Ishika | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

File: `results/tables/app_speed.csv`.

## E15 – Live tests: plan · [date, before the first trial]

- Four testers, each testing only themselves, with consent. No images are stored.
- Conditions: `good_light` and `dim`; optional `glasses`, `head_turn` and `far`.
- Seven expressions, three trials each per condition. Each expression is held for about 2 seconds and then logged, whether the prediction is right or wrong. Faces that are not detected are counted by hand.
- The app uses its default settings. The results are not used to change the model, the threshold or the app.

## E16 – Live tests: results · [date]

| Item | Result |
|---|---|
| Trials / testers / conditions | [ ] |
| Mean FPS (minimum) | [ ] |
| Top prediction correct | [ ] % |
| Shown labels correct | [ ] % |
| "Uncertain" | [ ] % |

| Expression | Trials | Correct | Uncertain | Most common wrong prediction |
|---|---|---|---|---|
| Angry | [ ] | [ ] | [ ] | [ ] |
| Disgust | [ ] | [ ] | [ ] | [ ] |
| Fear | [ ] | [ ] | [ ] | [ ] |
| Happy | [ ] | [ ] | [ ] | [ ] |
| Neutral | [ ] | [ ] | [ ] | [ ] |
| Sad | [ ] | [ ] | [ ] | [ ] |
| Surprise | [ ] | [ ] | [ ] | [ ] |

| Condition | Trials | Correct | Faces not detected |
|---|---|---|---|
| `good_light` | [ ] | [ ] | [ ] |
| `dim` | [ ] | [ ] | [ ] |
| [optional condition] | [ ] | [ ] | [ ] |

Files: `results/live_tests/`, `results/tables/live_test_*`, `results/figures/live_test_confusion.png`.
