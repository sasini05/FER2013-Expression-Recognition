"""

Verifies that the Python environment is ready for the FER2013 project.
Works both locally (Windows, CPU) and on Google Colab (GPU).

Usage (run from the project root):
    python scripts/check_environment.py
    python scripts/check_environment.py --data-dir data/fer2013

Exit code 0 = all checks passed, 1 = at least one check failed.
"""

import argparse
import importlib
import platform
import sys
from pathlib import Path

# Project root = the folder that contains this "scripts" folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# (import name, pip package name)
REQUIRED_PACKAGES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("sklearn", "scikit-learn"),
    ("cv2", "opencv-python"),
    ("yaml", "pyyaml"),
    ("tqdm", "tqdm"),
]

EXPECTED_NUM_CLASSES = 7


def check_python() -> bool:
    """Print Python and OS information. Python 3.11+ is required by recent PyTorch."""
    print("System")
    print(f"  Python         : {platform.python_version()} ({sys.executable})")
    print(f"  OS             : {platform.system()} {platform.release()}")
    print(f"  Project root   : {PROJECT_ROOT}")
    ok = sys.version_info >= (3, 11)
    if not ok:
        print("  [FAIL] Python 3.11 or newer is required.")
    return ok


def check_packages() -> bool:
    """Try to import every required package and print its version."""
    print("Packages")
    all_ok = True
    for module_name, pip_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"  [OK]      {pip_name:<15} {version}")
        except ImportError:
            print(f"  [MISSING] {pip_name:<15} -> install with: pip install {pip_name}")
            all_ok = False
    return all_ok


def check_torch() -> bool:
    """Check CUDA availability and run one convolution on a FER-sized batch."""
    import torch

    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    print("PyTorch")
    print(f"  CUDA available : {cuda}")
    if cuda:
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")

    # A fake batch of 64 grayscale 48x48 images, the same shape as FER2013 data
    x = torch.randn(64, 1, 48, 48, device=device)
    conv = torch.nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1).to(device)
    y = conv(x)
    print(f"  Test conv      : {tuple(x.shape)} -> {tuple(y.shape)} on {device}")
    return tuple(y.shape) == (64, 8, 48, 48)


def check_opencv() -> bool:
    """Check that OpenCV's Haar cascade face detector is available and loads.

    Note: OpenCV 5 moved CascadeClassifier into the contrib 'xobjdetect' module,
    so this project uses OpenCV 4.x (pinned in requirements.txt).
    """
    import cv2

    print("OpenCV")
    print(f"  Version        : {cv2.__version__}")

    if not hasattr(cv2, "CascadeClassifier"):
        print("  [FAIL] cv2.CascadeClassifier is not available in this OpenCV build.")
        print('         Fix: pip install "opencv-python>=4.10,<5"')
        return False

    cv2_data = getattr(cv2, "data", None)
    if cv2_data is None:
        print("  [FAIL] cv2.data not found, so the bundled Haar cascade files cannot be located.")
        return False

    cascade_path = Path(cv2_data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.is_file():
        print(f"  [FAIL] Cascade file not found: {cascade_path}")
        return False

    detector = cv2.CascadeClassifier(str(cascade_path))
    loaded = not detector.empty()
    print(f"  Haar cascade   : {'loaded' if loaded else 'FAILED TO LOAD'} ({cascade_path.name})")
    return loaded


def check_dataset(data_dir: Path) -> bool:
    """Check the dataset has train/ and test/ folders, each with 7 class folders."""
    print("Dataset")
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    print(f"  Location       : {data_dir}")
    if not data_dir.is_dir():
        print("  [FAIL] Folder not found.")
        return False

    all_ok = True
    for split in ("train", "test"):
        split_dir = data_dir / split
        if not split_dir.is_dir():
            print(f"  [FAIL] Missing '{split}' folder.")
            all_ok = False
            continue
        class_dirs = sorted(d.name for d in split_dir.iterdir() if d.is_dir())
        status = "OK" if len(class_dirs) == EXPECTED_NUM_CLASSES else "FAIL"
        print(f"  [{status}] {split:<5}: {len(class_dirs)} class folders -> {class_dirs}")
        if status == "FAIL":
            all_ok = False
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the project environment.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional path to the dataset folder containing train/ and test/.",
    )
    args = parser.parse_args()

    results = {"python": check_python()}
    print()
    results["packages"] = check_packages()
    print()
    # The torch/OpenCV checks need those packages, so only run them if imports worked
    if results["packages"]:
        results["torch"] = check_torch()
        print()
        results["opencv"] = check_opencv()
        print()
    if args.data_dir is not None:
        results["dataset"] = check_dataset(args.data_dir)
        print()

    print("Summary")
    for name, ok in results.items():
        print(f"  {name:<10}: {'PASS' if ok else 'FAIL'}")

    all_passed = all(results.values())
    print("\nAll checks passed." if all_passed else "\nSome checks FAILED - see details above.")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()