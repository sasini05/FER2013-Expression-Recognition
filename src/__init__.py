"""
Library code shared by the scripts, notebooks, tests and the webcam app.

    config.py      paths, class names, seeds, YAML loading
    utils.py       seeding, device selection, JSON helpers
    dataset.py     dataset class, preprocessing, augmentation, data loaders
    models.py      FERCNN (baseline and its variants) and FERVGG (final architecture)
    engine.py      training and evaluation loops
    metrics.py     accuracy, precision, recall, F1, confusion matrix
    results.py     loading and summarising finished runs
    plots.py       figures
    inference.py   flip averaging, temperature scaling, calibration error
    deployment.py  frozen final model: hash check, loading, prediction
    evaluation.py  test-evaluation helpers: duplicates, bootstrap, McNemar, robustness
"""
