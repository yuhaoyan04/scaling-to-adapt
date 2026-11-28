"""Read plain or losslessly compressed release metadata."""
from pathlib import Path
import gzip,json
from functools import lru_cache

def read_json(path):
    path=Path(path)
    if not path.exists()and path.suffix=='.json':path=path.with_suffix('.json.gz')
    payload=path.read_bytes()
    return json.loads(gzip.decompress(payload)if path.suffix=='.gz'else payload)

@lru_cache(maxsize=4)
def _publication(root):return read_json(Path(root)/'RELEASE.json')

def declared_local_artifact(root,path):
    """A source-only distribution declares exactly which inputs are not bundled."""
    manifest=_publication(str(Path(root).resolve()))
    if manifest.get('distribution') not in {'source-and-paper', 'source-and-recipes'}:return False
    relative=Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    return any(relative==prefix.rstrip('/')or relative.startswith(prefix.rstrip('/')+'/')for prefix in manifest['omitted_local_prefixes'])
