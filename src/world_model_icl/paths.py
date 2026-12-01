"""Checkout discovery and protection of immutable release artifacts."""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path


def project_root():
    explicit = os.environ.get("WM_ICL_ROOT")
    legacy = os.environ.get("WM_RESEARCH_ROOT")
    candidates = [Path(explicit)] if explicit else list(Path(__file__).resolve().parents)
    if legacy and not explicit:
        candidates.insert(0, Path(legacy))
    for path in candidates:
        metadata = path / "pyproject.toml"
        if metadata.is_file() and 'name = "wm-icl"' in metadata.read_text():
            return path.resolve()
    raise RuntimeError("Set WM_ICL_ROOT to the WM-ICL checkout")


@lru_cache(maxsize=4)
def _path_map(root):
    from world_model_icl.json_io import read_json

    return read_json(root / "docs/reproducibility/path_map.json")


def default_config():
    return Path(__file__).resolve().parent / "configs/strict_mechanism_grid.json"


def resolve_recorded_artifact(value):
    """Resolve original or relocated provenance references within the checkout."""
    root = project_root()
    path = Path(value)
    aliases = _path_map(root)
    mapped = aliases.get(str(value))
    if mapped is None and path.is_absolute():
        mapped = aliases.get("sha256:" + sha256(str(value).encode()).hexdigest())
    if mapped is not None:
        path = root / mapped
    elif not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError("Unbound external artifact in the recorded inputs")
    return path


def ensure_writable_output(path):
    path = Path(path).resolve()
    data = project_root() / "data"
    if not path.is_relative_to(data) or path == data:
        raise ValueError("Fresh outputs must resolve inside this checkout's data/runs/ directory")
    if not path.is_relative_to(data / "runs"):
        raise ValueError("Recorded release artifacts are immutable; write new outputs under data/runs/")
    return path
