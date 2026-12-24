# Facial Expression Recognition Using Deep Learning

**Module:** PUSL3123 AI and Machine Learning – Assessment 2
**Group members:** Sasini [full name, student ID] · Hesara [full name, student ID] · Visha [full name, student ID] · Ishika [full name, student ID]

A convolutional neural network, built in PyTorch and trained on FER2013, that classifies faces into seven expressions (angry, disgust, fear, happy, neutral, sad, surprise). A baseline CNN is improved through controlled experiments, and the selected model runs live on a webcam.

> Predictions describe **visible facial expressions**. They are not an assessment of how a person feels.

| Model | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Baseline CNN (mean of 3 seeds) | 0.514 | 0.563 | 0.539 |
| **Final model** (VGG-style CNN, 3-seed ensemble) | **0.684** | **0.718** (95% CI 0.707–0.729) | **0.709** (0.694–0.723) |

## Contents

1. [What you can run](#1-what-you-can-run)
2. [Project structure](#2-project-structure)
3. [Installation](#3-installation)
4. [Dataset](#4-dataset)
5. [Webcam application](#5-webcam-application)
6. [Viewing the results](#6-viewing-the-results)
7. [Reproducing the project from the start](#7-reproducing-the-project-from-the-start)
8. [Experiments](#8-experiments)
9. [Troubleshooting](#9-troubleshooting)
10. [Responsible use, AI assistance and references](#10-responsible-use-ai-assistance-and-references)

## 1. What you can run

| Goal | Needs | Time | Go to |
|---|---|---|---|
| Run the live webcam app | Installation, a webcam | About 10 minutes | Sections 3 and 5 |
| View all results | Nothing: open the notebooks and `results/` | – | Section 6 |
| Run the automatic tests | Installation | 1 minute | Section 3 |
| Re-train and re-evaluate everything | Installation, dataset, a GPU (Google Colab) | Many hours | Section 7 |

## 2. Project structure

```
app/          realtime_fer.py: the webcam application (Task 3)
configs/      one YAML file per experiment, plus deployment.yaml (frozen model) and app.yaml (app settings)
data/         place the dataset here (not included)
docs/         evidence_log.md: decisions, rules and results · ai_use_log.md: use of generative AI
models/       the three checkpoints of the final model
notebooks/    01 data inspection · 02 training on Google Colab · 03 results analysis
results/      tables and figures (index in results/README.md)
runs/         result files of every training run (weights not included)
scripts/      command-line programs, in the order of Section 7
splits/       the training/validation split, test file list and normalisation statistics
src/          library code used by all of the above
tests/        automatic tests
```

## 3. Installation

Tested on Windows 11 with Python 3.12. Python 3.11 or newer is required; no GPU is needed for the app.

**Step 1.** Unzip the project and open a terminal **in the project folder** (the one that contains this README).

**Step 2.** Create and activate a virtual environment.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, run this first, in the same window: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Step 3.** Install the packages.

```
pip install -r requirements.txt
```

`requirements-lock.txt` lists the exact versions used on the development laptop.

**Step 4.** Check the installation. Both commands should finish without a failure.

```
python scripts/check_environment.py
python -m pytest -q
```

Expected: `All checks passed.`, then `73 passed, 1 skipped`. The skipped test needs the dataset; with the dataset in place, all 74 pass.

## 4. Dataset

The app and the saved results do not need the dataset. Training and evaluation do.

Download FER2013 from the module's DLE page and arrange it like this:

```
data/fer2013/train/angry  …  data/fer2013/train/surprise      (28,709 images)
data/fer2013/test/angry   …  data/fer2013/test/surprise       (7,178 images)
```

Check it with `python scripts/check_environment.py --data-dir data/fer2013`.

Only these two folders are used. The validation set is taken from the training folder. The test folder is opened once, by `scripts/evaluate_test.py`, after the final model was frozen.

## 5. Webcam application

**Step 1.** Check that `models/` contains these files. The app compares their SHA-256 hashes with `configs/deployment.yaml` and refuses to run if they differ.

```
models/c3_vggbn_robust_aug_seed42.pt
models/c3_vggbn_robust_aug_seed43.pt
models/c3_vggbn_robust_aug_seed44.pt
```

**Step 2.** Run the setup check. It opens no window and should end with `RESULT: PASS`.

```
python app/realtime_fer.py --check
```

**Step 3.** Start the app.

```
python app/realtime_fer.py
```

Use `--camera 1` for a second camera. Face the camera, with light on your face, about 50 cm away. Click the video window once so that it receives key presses.

| Key | Action |
|---|---|
| `q` or Esc | Quit |
| `p` | Show or hide the probability of every class |
| `c` | Show or hide the 48×48 image the model receives |
| `s` | Save a screenshot to `results/app_screenshots/` |
| `1`–`7` | Set the intended expression (angry, disgust, fear, happy, neutral, sad, surprise) |
| Space | Log one live-test trial to `results/live_tests/` |

**How each frame is processed:** webcam frame → grayscale → face detection (OpenCV Haar cascade, every second frame) → square crop → resize to 48×48 → normalise with the training mean and standard deviation → three CNNs, probabilities averaged → temperature scaling → average over the last 0.5 s → label and confidence on screen. If the confidence is below 0.55, the app shows "Uncertain"; this threshold was chosen on the validation set.

| Option | Meaning | Default |
|---|---|---|
| `--detect-every N` | Detect faces on every Nth frame | 2 |
| `--smoothing-seconds S` | Time window for smoothing the prediction | 0.5 |
| `--threads N` | CPU threads for PyTorch (`--check` shows the fastest) | PyTorch default |
| `--detector yunet` | Use OpenCV's YuNet detector, which copes better with turned heads. Needs `face_detection_yunet_2023mar.onnx` from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) in `models/` | `haar` |
| `--source video.mp4` | Use a video file instead of the webcam | – |
| `--tester`, `--condition` | Labels stored with each live-test trial | – |

`python scripts/summarise_live_tests.py` turns the logged trials into tables and a confusion matrix.

## 6. Viewing the results

Open the notebooks in VS Code or run `jupyter notebook`. Their outputs are saved, so nothing has to be run.

| File | Shows |
|---|---|
| `notebooks/01_data_exploration.ipynb` | Class balance, image checks, duplicates and what they mean for preprocessing |
| `notebooks/03_results_analysis.ipynb` | Baseline, ablation study, model selection, component analysis and test results, with discussion |
| `results/README.md` | Which table or figure belongs to which experiment |
| `docs/evidence_log.md` | Rules, decisions and results |

To re-run notebook 03, choose the `.venv` kernel and **Run All**. It reads `results/` and `runs/`; the image grids are skipped if the dataset is missing.

## 7. Reproducing the project from the start

Run the commands in this order from the project folder, with the virtual environment active. Every step uses the output of the one before it. **Steps 3 to 11 overwrite the files in `results/`, so work on a copy of the project.**

**Step 1 – Inspect the data and make the split.** Checks every training image, finds duplicates, splits the training folder into 24,608 training and 4,101 validation images, and computes the normalisation statistics. Then run notebook 01.

```
python scripts/make_splits.py
```

**Step 2 – Test the pipeline** with two short epochs on a few images.

```
python scripts/train.py --config configs/baseline.yaml --smoke-test
```

**Step 3 – Train the models.** Use `notebooks/02_colab_training.ipynb` on a Google Colab GPU; its first cell lists what to put on Google Drive. Then copy the run folders from Drive into `runs/`. One model can also be trained locally, which is slow without a GPU:

```
python scripts/train.py --config configs/baseline.yaml --seed 42
```

**Step 4 – Check that every run is complete.** This needs the `best.pt` weights that training writes.

```
python scripts/check_run_integrity.py --runs-dir runs --prefix ""
```

**Step 5 – Compare the single-change experiments E1–E7 with the baseline.**

```
python scripts/compare_experiments.py
```

**Step 6 – Compare the combined model and its leave-one-out versions.**

```
python scripts/compare_experiments.py --experiments baseline e2_dropout e3_augmentation e5_lr_schedule e6_width e7_depth final_no_dropout final_no_augmentation final_no_lr_schedule final_no_width final_no_depth final_model --prefix final
python scripts/compare_experiments.py --experiments final_model final_no_dropout final_no_augmentation final_no_lr_schedule final_no_width final_no_depth --reference final_model --prefix loo
```

**Step 7 – Compare the VGG-style models, then choose the inference option.**

```
python scripts/compare_experiments.py --experiments baseline c0_vggbn c1_vggbn_head_dropout c2_vggbn_sqrt_weights c3_vggbn_robust_aug --prefix stage5c_vs_baseline
python scripts/inference_options.py --experiments final_no_dropout c0_vggbn c1_vggbn_head_dropout c2_vggbn_sqrt_weights c3_vggbn_robust_aug --prefix stage5c
python scripts/benchmark_inference.py --configs configs/final_no_dropout.yaml configs/c3_vggbn_robust_aug.yaml
```

**Step 8 – Analyse the components of the final model.**

```
python scripts/compare_experiments.py --experiments baseline e1_batchnorm e3_augmentation e5_lr_schedule e7_depth e8_gap_head e9_adamw_weight_decay e10_label_smoothing e11_robust_augmentation e12_four_blocks e13_60_epochs --prefix stage5d_add_to_baseline
python scripts/compare_experiments.py --experiments c3_vggbn_robust_aug c0_vggbn c3_fc_head c3_no_batchnorm c3_one_conv_per_block c3_three_blocks c3_no_label_smoothing c3_adam_no_weight_decay c3_constant_lr c3_40_epochs --reference c3_vggbn_robust_aug --prefix stage5d_remove_from_c3
```

**Step 9 – Freeze and verify the final model.** `--force` is needed because `configs/deployment.yaml` already exists.

```
python scripts/freeze_final_model.py --force
python scripts/verify_frozen_model.py
```

**Step 10 – Evaluate on the test set.** Needs the weights of the `baseline` and `c0_vggbn` runs. The script refuses to run twice; `--overwrite` is needed here because the results of the original evaluation are included.

```
python scripts/evaluate_test.py --overwrite
```

**Step 11 – Choose the app's "Uncertain" threshold, run notebook 03 and start the app** (Section 5).

```
python scripts/choose_confidence_threshold.py
```

Steps 5, 6, 7 (first command) and 8 also work with the result files included in `runs/`, without re-training. The remaining steps need the trained weights: [link to shared Drive folder with all run weights]. GPU training is not repeatable to the last digit, so re-trained scores differ slightly.

## 8. Experiments

All experiments use the same split, the same seeds (42, 43, 44) and the same metrics. The main metric is validation macro-F1, because the classes are very unbalanced. A result is a "clear improvement" only if its worst seed beats the best seed of its reference.

| Configs | Question | Outcome |
|---|---|---|
| `baseline` | How far does a simple 3-block CNN get? | Macro-F1 0.514; strong overfitting |
| `e1`–`e7` | Which single change helps: batch norm, dropout, augmentation, class weights, learning-rate schedule, width, depth? | Augmentation (+0.057) and dropout (+0.041) help most |
| `final_model`, `final_no_*` | Do the helpful changes work together? | Not all of them: dropout with augmentation over-regularises. `final_no_dropout` is best (0.609) |
| `c0`–`c3` | Does a deeper VGG-style network with batch norm and global average pooling do better? | Yes, by about +0.15 over the baseline. C3 is selected (0.666; ensemble of three seeds 0.684) |
| `e8`–`e13`, `c3_*` | What does each component of C3 contribute? | Network size, depth and batch norm matter most (−0.030 to −0.054 when removed) |

## 9. Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment and run `pip install -r requirements.txt`. Run commands from the project folder |
| `Frozen checkpoint check failed` | One of the three files in `models/` is missing or changed. Copy it again |
| `No working camera found` | Close other programs that use the camera (Teams, Zoom), allow camera access in the system's privacy settings, or try `--camera 1` |
| Keys do nothing | Click the video window first |
| Low frame rate | Plug the laptop in and try the thread count suggested by `--check` |
| `cv2.CascadeClassifier is not available` | OpenCV 5 is installed. Run `pip install "opencv-python>=4.10,<5"` |

## 10. Responsible use, AI assistance and references

**Responsible use.** The app stores no video. Screenshots are saved only when `s` is pressed. Only people who agreed were filmed. FER2013 contains label errors, and its mix of ages and ethnicities is not documented, so the model may work less well for some groups. It must not be used to judge people's emotions or to make decisions about them.

**AI assistance.** This project was developed with assistance from Claude (Anthropic). The source files carry a reference, and `docs/ai_use_log.md` describes how it was used.

**References**

- Goodfellow, I. J. et al. (2013) 'Challenges in representation learning: a report on three machine learning contests', *ICONIP 2013*. (FER2013 dataset)
- Simonyan, K. and Zisserman, A. (2015) 'Very deep convolutional networks for large-scale image recognition', *ICLR 2015*. (VGG design)
- Ioffe, S. and Szegedy, C. (2015) 'Batch normalization: accelerating deep network training by reducing internal covariate shift', *ICML 2015*.
- Guo, C. et al. (2017) 'On calibration of modern neural networks', *ICML 2017*. (Temperature scaling)
- Viola, P. and Jones, M. (2001) 'Rapid object detection using a boosted cascade of simple features', *CVPR 2001*. (Haar cascade)
- Pramerdorfer, C. and Kampel, M. (2016) 'Facial expression recognition using convolutional neural networks: state of the art', arXiv:1612.02903.
- Khaireddin, Y. and Chen, Z. (2021) 'Facial emotion recognition: state of the art performance on FER2013', arXiv:2105.03588.
- Software: PyTorch, torchvision, OpenCV, scikit-learn, NumPy, pandas, Matplotlib, SciPy.