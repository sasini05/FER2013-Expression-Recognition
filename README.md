# Facial Expression Recognition Using Deep Learning

**Module:** PUSL3123 – AI and Machine Learning (Assessment 2)
**Author:** <Your Name> (<Student ID>)

A PyTorch convolutional neural network trained on FER2013 to classify seven facial
expressions (angry, disgust, fear, happy, neutral, sad, surprise), improved through a
controlled ablation study and deployed in a real-time webcam application.

> Predictions describe **visible facial expressions**, not a person's actual emotional state.

## Project status

| Phase | Description | Status |
|---|---|---|
| 1 | Repository and environment setup | ✅ |
| 2 | Dataset preparation and exploration | ⏳ |
| 3 | Core pipeline (data, model, training engine) | ⏳ |
| 4 | Baseline training and evaluation | ⏳ |
| 5 | Ablation study and model selection | ⏳ |
| 6 | Locked test-set evaluation | ⏳ |
| 7 | Real-time application | ⏳ |
| 8 | Live testing and evidence | ⏳ |
| 9 | Video demonstration | ⏳ |
| 10 | Report and submission | ⏳ |

## Repository structure

```
configs/     YAML configuration for each experiment
src/         Reusable library code (dataset, models, training, metrics, plots)
scripts/     Command-line entry points (splits, training, comparison, test evaluation)
app/         Real-time webcam application
notebooks/   Exploration, Colab training and results analysis
tests/       Sanity tests
splits/      Reproducible train/validation partitions (committed)
results/     Curated figures and tables used in the report (committed)
docs/        Evidence log, AI-use log, live test protocol, video script
data/        FER2013 dataset (not committed – obtain from the module DLE page)
runs/        Raw experiment outputs (not committed – stored on Google Drive)
models/      Final trained model (not committed)
```

## Local setup (Windows, PowerShell)

```powershell
git clone https://github.com/<your-username>/fer2013-expression-recognition.git
cd fer2013-expression-recognition
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_environment.py
```

## Dataset

FER2013 as provided on the PUSL3123 DLE page. Place it at `data/fer2013/train/` and
`data/fer2013/test/`. The dataset is not redistributed in this repository.
The provided test set is used only once, for the final evaluation.

## Google Colab workflow

Training runs in `notebooks/02_colab_training.ipynb`, which mounts Google Drive, clones this
repository, and saves run outputs to `MyDrive/PUSL3123_FER/runs/`.

## Reproducing results

_To be completed in later phases._

## Results summary

_To be completed in later phases._

## Responsible use and AI assistance

_To be completed according to university policy._