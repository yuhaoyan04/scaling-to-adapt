"""Checkout discovery and protection of immutable release artifacts."""
from pathlib import Path
import os
import json
from functools import lru_cache

def project_root():
 explicit=os.environ.get("WM_ICL_ROOT")
 legacy=os.environ.get("WM_RESEARCH_ROOT")
 candidates=[Path(explicit)]if explicit else ([Path(legacy)]if legacy else[])+list(Path(__file__).resolve().parents)
 for p in candidates:
  meta=p/"pyproject.toml"
  if meta.is_file()and 'name = "wm-icl"'in meta.read_text():return p.resolve()
 raise RuntimeError("Set WM_ICL_ROOT to the WM-ICL checkout")

def default_config():
 return Path(__file__).resolve().parent/"configs/strict_mechanism_grid.json"

@lru_cache(maxsize=4)
def _path_map(root):
 from world_model_icl.json_io import read_json
 return read_json(root/"docs/reproducibility/path_map.json")

def resolve_recorded_artifact(value):
 """Relocate a provenance path; never fall back to another workspace."""
 root=project_root();path=Path(value)
 mapped=_path_map(root).get(str(value))
 if mapped is not None:path=root/mapped
 elif not path.is_absolute():path=root/path
 path=path.resolve()
 if not path.is_relative_to(root):raise ValueError("Unbound external artifact: "+str(value))
 return path

def ensure_writable_output(path):
 path=Path(path).resolve();data=project_root()/"data"
 if not path.is_relative_to(data)or path==data:raise ValueError("Fresh outputs must resolve inside this checkout's data/runs/ directory")
 if not path.is_relative_to(data/"runs"):
  raise ValueError("Recorded release artifacts are immutable;write new outputs under data/runs/")
 return path
