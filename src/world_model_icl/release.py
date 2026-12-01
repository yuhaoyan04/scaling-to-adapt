"""Inspect and replay registered runs in a reader-facing checkout."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from world_model_icl.json_io import read_json
from world_model_icl.paths import ensure_writable_output, project_root


def digest(path):
    hasher = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def artifact_manifest(root):
    return read_json(root / "docs/reproducibility/binary_objects.json")


def verify(root, deep=False, artifacts=False):
    manifest = read_json(root / "RELEASE.json")
    errors = []
    for name, binding in manifest["files"].items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            errors.append(f"External release file: {name}")
        elif not path.is_file():
            errors.append(f"Missing: {name}")
        elif digest(path) != binding["sha256"]:
            errors.append(f"Digest mismatch: {name}")

    check_artifacts = artifacts or deep or manifest.get("distribution") not in {
        "source-and-paper", "source-and-recipes",
    }
    objects = artifact_manifest(root) if check_artifacts else {}
    for checksum, row in objects.items():
        relative = row["release_path"]
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            errors.append(f"Missing/external artifact: {relative}")
        elif path.stat().st_size != row["bytes"]:
            errors.append(f"Size mismatch: {relative}")
        elif deep and digest(path) != checksum:
            errors.append(f"Binary digest mismatch: {relative}")

    local_workspaces = {root / ".git", root / ".venv", root / "data/runs"}
    for folder, dirs, files in os.walk(root):
        parent = Path(folder)
        dirs[:] = [name for name in dirs if parent / name not in local_workspaces]
        for name in (*dirs, *files):
            path = parent / name
            if path.is_symlink() and (not path.exists() or not path.resolve().is_relative_to(root)):
                errors.append(f"Broken/external symlink: {path.relative_to(root)}")
    verification = {
        "passed": not errors,
        "source_document_files": len(manifest["files"]),
        "binary_objects": len(objects),
        "binary_verification": (
            "full-byte SHA256" if deep else "presence and size"
        ) if check_artifacts else "source distribution",
        "errors": errors,
    }
    print(json.dumps(verification, indent=2))
    if errors:
        raise SystemExit(1)


def recorded_paths(record):
    return [arg["path"] for arg in record["arguments"] if isinstance(arg, dict)]


def command_inputs(record, root):
    """List explicit file inputs, dataset members and adjacent manifests."""
    published = read_json(root / "RELEASE.json")["files"]
    index = {
        row["release_path"]: {"sha256": checksum, "bytes": row["bytes"]}
        for checksum, row in artifact_manifest(root).items()
    }
    index.update(published)
    inputs = {}
    for relative in recorded_paths(record):
        path = Path(relative)
        candidates = [relative, relative + ".manifest.json"]
        if path.name == "checkpoint.pt":
            candidates.append(str(path.with_name("manifest.json")))
        if relative not in index:
            members = [name for name in index if name.startswith(relative + "/")]
            if members:
                candidates = [*members, *candidates[1:]]
        for name in candidates:
            if name not in index and name != relative:
                continue
            local = (root / name).resolve()
            if not local.is_relative_to(root):
                raise ValueError(f"Input resolves outside the checkout: {name}")
            inputs[name] = {"present": local.is_file(), **index.get(name, {})}
    return {"command_id": record["id"], "inputs": dict(sorted(inputs.items()))}


def command_argv(record, root, output, device):
    argv = [
        str(root / arg["path"]) if isinstance(arg, dict) else str(arg)
        for arg in record["arguments"]
    ]
    for flag, value in (("--output", str(output)), ("--device", device)):
        if flag in argv:
            argv[argv.index(flag) + 1] = value
        else:
            argv.extend((flag, value))
    return [sys.executable, "-m", record["module"], *argv]


def list_recipes(root, args):
    rows = read_json(root / "data/experiment_result/protocols/INDEX.json")["models"]
    rows = [
        row for row in rows
        if (not args.study or args.study in row["study"])
        and (not args.model or row["model_sha256"].startswith(args.model))
    ]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for row in rows:
        print(f'{row["model_sha256"][:16]}  {row["study"]}  seed={row["WM_seed"]}'
              f'  {row["experiment_id"]}  {row["config"]}')


def list_commands(records, args):
    rows = [
        row for row in records
        if (not args.study or args.study in row["scope"])
        and (not args.module or row["module"].rsplit(".", 1)[-1] == args.module)
    ]
    if args.limit:
        rows = rows[:args.limit]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("Command ID           Study                          Module")
    for row in rows:
        print(f'{row["id"]}  {row["scope"]:<29}  {row["module"].rsplit(".", 1)[-1]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    recipes = sub.add_parser("recipes", help="Find frozen training recipes")
    recipes.add_argument("--study")
    recipes.add_argument("--model")
    recipes.add_argument("--json", action="store_true")
    commands = sub.add_parser("commands", help="Find recorded commands by study and module")
    commands.add_argument("--study")
    commands.add_argument("--module", help="Filter by the final component of the Python module name")
    commands.add_argument("--limit", type=int, default=20, help="Maximum rows, or zero for all")
    commands.add_argument("--json", action="store_true")
    check = sub.add_parser("verify", help="Verify the release manifest")
    check.add_argument("--deep", action="store_true", help="Hash all separately supplied artifacts")
    check.add_argument("--artifacts", action="store_true", help="Check all separately supplied artifact sizes")
    reproduce = sub.add_parser("reproduce", help="Inspect or run a recorded command")
    reproduce.add_argument("--id", required=True)
    reproduce.add_argument("--output", type=Path)
    reproduce.add_argument("--device", default="cpu")
    mode = reproduce.add_mutually_exclusive_group()
    mode.add_argument("--inputs", action="store_true", help="List recorded file inputs with available checksums")
    mode.add_argument("--execute", action="store_true")

    args = parser.parse_args()
    root = project_root()
    if args.command == "verify":
        return verify(root, args.deep, args.artifacts)
    if args.command == "recipes":
        return list_recipes(root, args)
    records = read_json(root / "docs/reproducibility/commands.json")["commands"]
    if args.command == "commands":
        if args.limit < 0:
            parser.error("--limit must be nonnegative")
        return list_commands(records, args)

    matches = [row for row in records if row["id"] == args.id]
    if len(matches) != 1:
        reproduce.error("Unknown command ID. Use wm-icl commands to find a recorded command.")
    record = matches[0]
    if args.inputs:
        print(json.dumps(command_inputs(record, root), indent=2))
        return
    if args.output is None:
        reproduce.error("--output is required to print or run a command")
    output = ensure_writable_output(args.output)
    if output.exists():
        raise FileExistsError(output)
    argv = command_argv(record, root, output, args.device)
    print(shlex.join(argv), flush=True)
    if args.execute:
        inputs = command_inputs(record, root)["inputs"]
        missing = [name for name, row in inputs.items() if not row["present"]]
        if missing:
            reproduce.error("Restore the recorded inputs first:\n" + "\n".join(missing))
        subprocess.run(argv, cwd=root, check=True)


if __name__ == "__main__":
    main()
