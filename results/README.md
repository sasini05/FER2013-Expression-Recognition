# Results index

Every file name starts with a prefix that shows which experiment it belongs to. Tables are in `tables/`, figures in `figures/`.

| Prefix | Content | Data | Made by |
|---|---|---|---|
| `class_distribution`, `split_`, `sample_grid`, `mean_face_` | Data inspection | Training folder (test folder: counts only) | `make_splits.py`, notebook 01 |
| `baseline_` | Baseline CNN | Validation | Notebook 03, Section 1 |
| `ablation_` | E1–E7, one change each, against the baseline | Validation | `compare_experiments.py` |
| `final_` | Combined model and its leave-one-out versions against the baseline | Validation | `compare_experiments.py` |
| `loo_` | The same leave-one-out versions against the combined model | Validation | `compare_experiments.py` |
| `selected_`, `baseline_vs_selected` | `final_no_dropout`, the best model before the VGG-style networks | Validation | Notebook 03, Section 3 |
| `stage5c_vs_baseline_` | **VGG-style models C0–C3 against the baseline** | Validation | `compare_experiments.py` |
| `stage5c_` | C0–C3 against `final_no_dropout` | Validation | `compare_experiments.py` |
| `stage5c_variants_` | C1–C3 against C0 | Validation | `compare_experiments.py` |
| `stage5c_inference_options`, `stage5c_temperatures` | Single model, ensemble and flip averaging; calibration | Validation | `inference_options.py` |
| `stage5d_add_to_baseline_` | One component of C3 added to the baseline | Validation | `compare_experiments.py` |
| `stage5d_remove_from_c3_` | One component removed from C3 | Validation | `compare_experiments.py` |
| `frozen_model_resize_parity` | Resize method for the app | Validation | `verify_frozen_model.py` |
| `test_`, `test_evaluation.json` | **Final test evaluation** of the frozen model and the baseline | Test | `evaluate_test.py` |
| `app_threshold_validation` | "Uncertain" threshold of the app | Validation | `choose_confidence_threshold.py` |
| `app_speed` | Speed of the app on each laptop | – | `realtime_fer.py --check` |
| `live_tests/`, `live_test_` | Live webcam trials and their summary | Live webcam | `realtime_fer.py`, `summarise_live_tests.py` |

Common endings: `_summary` (mean and standard deviation per experiment), `_seed_metrics` (every run), `_per_class_f1` and `_per_class_recall`, `_report_table` (formatted for the report).