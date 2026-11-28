"""Inspect retained recipes, verify artifacts, and replay recorded commands."""
from pathlib import Path
import argparse,hashlib,json,shlex,subprocess,sys
from world_model_icl.paths import project_root,ensure_writable_output
from world_model_icl.json_io import read_json

def read(path):return read_json(path)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb")as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()

def verify(root,deep=False,artifacts=False):
    manifest=read(root/"RELEASE.json");errors=[]
    for name,binding in manifest["files"].items():
        path=root/name
        if not path.is_file():errors.append("Missing: "+name)
        elif sha(path)!=binding["sha256"]:errors.append("Digest mismatch: "+name)
    check_artifacts=artifacts or deep or manifest.get('distribution') not in {'source-and-paper', 'source-and-recipes'}
    objects=read(root/"docs/reproducibility/binary_objects.json")if check_artifacts else {}
    for h,row in objects.items():
        path=(root/row["release_path"]).resolve()
        if not path.is_relative_to(root)or not path.is_file():errors.append("Missing/external artifact: "+row["release_path"]);continue
        if path.stat().st_size!=row["bytes"]:errors.append("Size mismatch: "+row["release_path"])
        elif deep and sha(path)!=h:errors.append("Binary digest mismatch: "+row["release_path"])
    for path in root.rglob("*"):
        if path.is_symlink()and(not path.exists()or not path.resolve().is_relative_to(root)):errors.append("Broken/external symlink: "+str(path.relative_to(root)))
    result=dict(passed=not errors,source_document_files=len(manifest["files"]),binary_objects=len(objects),binary_verification=("full-byte SHA256"if deep else"presence and size;use --deep for full-byte SHA256")if check_artifacts else"not bundled in this distribution;use --artifacts after restoring local inputs",errors=errors)
    print(json.dumps(result,indent=2))
    if errors:raise SystemExit(1)

def command_argv(record,root,output,device):
    argv=[str(root/x["path"])if isinstance(x,dict)and set(x)=={"path"}else str(x)for x in record["arguments"]]
    if "--output"in argv:argv[argv.index("--output")+1]=str(output)
    else:argv +=["--output",str(output)]
    if "--device"in argv:argv[argv.index("--device")+1]=device
    else:argv +=["--device",device]
    return [sys.executable,"-m",record["module"],*argv]

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    recipes=sub.add_parser("recipes");recipes.add_argument("--study");recipes.add_argument("--model");recipes.add_argument("--json",action="store_true")
    commands = sub.add_parser("commands", help="Find recorded commands by study and module")
    commands.add_argument("--study", help="Filter by study name, for example scaling/MG")
    commands.add_argument("--module", help="Filter by the final component of the Python module name")
    commands.add_argument("--limit", type=int, default=20, help="Maximum rows to display, or zero for all")
    commands.add_argument("--json", action="store_true")
    check=sub.add_parser("verify");check.add_argument("--deep",action="store_true");check.add_argument("--artifacts",action="store_true")
    reproduce=sub.add_parser("reproduce");reproduce.add_argument("--id",required=True);reproduce.add_argument("--output",type=Path,required=True);reproduce.add_argument("--device",default="cpu");reproduce.add_argument("--execute",action="store_true")
    args=parser.parse_args();root=project_root()
    if args.command=="verify":return verify(root,args.deep,args.artifacts)
    if args.command=="recipes":
        rows=read(root/"data/experiment_result/protocols/INDEX.json")["models"]
        if args.study:rows=[r for r in rows if args.study in r["study"]]
        if args.model:rows=[r for r in rows if r["model_sha256"].startswith(args.model)]
        if args.json:print(json.dumps(rows,indent=2))
        else:
            for r in rows:print(f'{r["model_sha256"][:16]}  {r["study"]}  seed={r["WM_seed"]}  {r["experiment_id"]}  {r["config"]}')
        return
    records=read(root/"docs/reproducibility/commands.json")["commands"]
    if args.command == "commands":
        if args.limit < 0:
            parser.error("--limit must be nonnegative")
        scoped = (
            row for row in records
            if (not args.study or args.study in row["scope"])
            and (not args.module or row["module"].rsplit(".", 1)[-1] == args.module)
        )
        rows = list(scoped)
        if args.limit:
            rows = rows[:args.limit]
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print("Command ID           Study                          Module")
            for row in rows:
                print(f'{row["id"]}  {row["scope"]:<29}  {row["module"].rsplit(".", 1)[-1]}')
        return
    matches=[r for r in records if r["id"]==args.id]
    if len(matches)!=1:raise ValueError("Unknown command ID;see docs/reproducibility/commands.json")
    record=matches[0];output=ensure_writable_output(args.output)
    if output.exists():raise FileExistsError(output)
    argv=command_argv(record,root,output,args.device);print(shlex.join(argv),flush=True)
    if args.execute:subprocess.run(argv,cwd=root,check=True)

if __name__=="__main__":main()
