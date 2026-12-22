import argparse
import shutil
import sys
from datetime import date
from pathlib import Path
import pandas as pd
import yaml


PROJECT_ROOT= Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL
