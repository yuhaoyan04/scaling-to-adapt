"""Read hash-bound figure inputs from this checkout."""
from pathlib import Path
import csv
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]

# Archived nominal budget omitted from the paper's MG scaling comparisons.
MG_LOWEST_COMPUTE = 1.236e12


def resolve_source(name, expected_sha=None):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise FileNotFoundError(name)
    if expected_sha is not None:
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f'Figure input hash mismatch for {name}')
    return path


def read_csv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        return json.load(stream)
