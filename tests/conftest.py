"""Shared paths / loaders for the lightweight CPU-only test suite.

Run from the repository root:  python -m pytest tests -q
"""
import csv
import json
import os
import pathlib
import sys

import pytest

# Keep all model construction / load_state_dict calls on CPU.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def repo_root():
    return ROOT


def read_csv(rel):
    with open(ROOT / rel, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(rel):
    with open(ROOT / rel, encoding="utf-8-sig") as f:
        return json.load(f)
