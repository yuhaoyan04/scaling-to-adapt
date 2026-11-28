"""Hash-authorized relocation of executed diagnostic registrations."""
from pathlib import Path
import hashlib,json
from world_model_icl.paths import project_root

def read_registration(path):
    path=Path(path).resolve();root=project_root();raw=json.loads(path.read_text())
    if "release_binding"not in raw:return raw
    records=json.loads((root/"docs/reproducibility/runtime_registrations.json").read_text())
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if not any((root/r["path"]).resolve()==path and r["sha256"]==digest for r in records):
        raise ValueError("Unregistered relocated diagnostic input")
    def expand(value):
        if isinstance(value,dict):return {k:expand(v)for k,v in value.items()}
        if isinstance(value,list):return [expand(v)for v in value]
        if isinstance(value,str)and value.startswith(("data/","src/","docs/","paper/")):return str(root/value)
        return value
    return expand(raw)

def validate_relocated_config(config_path,config,experiment_id,expected_setting,expected_file_sha):
    from world_model_icl.data import world_model_setting_sha256
    if hashlib.sha256(Path(config_path).read_bytes()).hexdigest()!=expected_file_sha:
        raise ValueError("Relocated configuration changed")
    if world_model_setting_sha256(config,experiment_id)!=expected_setting:
        raise ValueError("Relocated effective WM recipe changed")
