"""Reader-release boundaries and executed scientific recipe regression guards."""
from pathlib import Path
import json,hashlib
import pytest
from world_model_icl.paths import project_root,ensure_writable_output,resolve_recorded_artifact
from world_model_icl.data import load_config,world_model_setting_sha256,experiment_training_spec,allowed_training_seeds
from world_model_icl.release import command_argv, command_inputs, verify
from world_model_icl.recorded_inputs import read_registration
from world_model_icl.json_io import read_json,declared_local_artifact

ROOT=project_root()
def read(path):return read_json(path)

def test_every_retained_recipe_matches_its_measured_producer():
    index=read(ROOT/'data/experiment_result/protocols/INDEX.json');configs={}
    assert not index['failures']
    for row in index['models']:
        path=ROOT/row['config']
        if row['config']not in configs:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['config_sha256']
            configs[row['config']]=load_config(path)
        config=configs[row['config']]
        assert world_model_setting_sha256(config,row['experiment_id'])==row['world_model_setting_sha256']
        assert row['WM_seed']in allowed_training_seeds(config,experiment_training_spec(config,row['experiment_id']))

@pytest.mark.parametrize('folder',['data/final_data','data/experiment_result','paper','src','data'])
def test_new_execution_cannot_overwrite_a_recorded_release(folder):
    with pytest.raises(ValueError):ensure_writable_output(ROOT/folder/'new_output')

def test_new_execution_accepts_a_fresh_run():
    path=ROOT/'data/runs/example/prediction.json'
    assert ensure_writable_output(path)==path

def test_stale_workspace_environment_cannot_redirect_the_release(monkeypatch,tmp_path):
    monkeypatch.delenv('WM_ICL_ROOT',raising=False)
    monkeypatch.setenv('WM_RESEARCH_ROOT',str(tmp_path/'retired_workspace'))
    assert project_root()==ROOT

def test_unmapped_external_provenance_never_becomes_a_runtime_dependency(tmp_path):
    outside=tmp_path/'external_checkpoint.pt';outside.write_bytes(b'not a release artifact')
    with pytest.raises(ValueError):resolve_recorded_artifact(outside)

def test_all_command_inputs_are_internal_and_available():
    packet=read(ROOT/'docs/reproducibility/commands.json')
    assert not packet['unresolved']
    for record in packet['commands']:
        assert '--recovery-checkpoint'not in record['arguments']
        for value in record['arguments']:
            if isinstance(value,dict):
                assert set(value)=={'path'}
                path=(ROOT/value['path']).resolve()
                assert path.is_relative_to(ROOT)and(path.exists()or declared_local_artifact(ROOT,path)),(record['id'],value)
            else:assert not str(value).startswith('/'),(record['id'],value)

def test_replay_output_and_device_are_explicit():
    packet=read(ROOT/'docs/reproducibility/commands.json');record=packet['commands'][0]
    output=ROOT/'data/runs/example/WM';argv=command_argv(record,ROOT,output,'cpu')
    assert argv[argv.index('--output')+1]==str(output)
    assert argv[argv.index('--device')+1]=='cpu'


def test_replay_lists_bound_dataset_checkpoint_and_manifests():
    packet = read(ROOT / "docs/reproducibility/commands.json")
    record = next(row for row in packet["commands"] if row["id"] == "25837ab28641014b5184")
    report = command_inputs(record, ROOT)
    assert report["command_id"] == record["id"]
    files = report["inputs"]
    assert len(files) == 5
    assert {Path(name).name for name in files} >= {
        "checkpoint.pt", "manifest.json", "final.npz", "final.npz.manifest.json",
    }
    assert all(len(info["sha256"]) == 64 and info["bytes"] > 0 for info in files.values())


def test_replay_preserves_archived_evaluation_parameters():
    packet = read(ROOT / "docs/reproducibility/commands.json")
    record = next(row for row in packet["commands"] if row["id"] == "25837ab28641014b5184")
    args = record["arguments"]
    path = args[args.index("--config") + 1]["path"]
    config = load_config(ROOT / path)
    target = args[args.index("--target-experiment-id") + 1]
    intervention = config["context_intervention_studies"]["REVIEW_identity"]
    assert intervention["base_experiment"] == target
    assert intervention["context_counts"] == [0, 64, 256]
    assert config["evaluation_numerics_studies"]["REVIEW_IEEE32"]["target_experiment_id"] == target


def test_release_verification_ignores_local_virtualenv_but_checks_source_links(tmp_path, capsys):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "RELEASE.json").write_text(json.dumps({
        "distribution": "source-and-recipes", "files": {},
    }))
    interpreter = tmp_path / "python"
    interpreter.touch()
    for relative in (".venv/bin/python", "data/runs/example/python"):
        path = checkout / relative
        path.parent.mkdir(parents=True)
        path.symlink_to(interpreter)
    verify(checkout)
    assert json.loads(capsys.readouterr().out)["passed"]

    (checkout / "external.py").symlink_to(interpreter)
    with pytest.raises(SystemExit):
        verify(checkout)
    assert json.loads(capsys.readouterr().out)["errors"] == [
        "Broken/external symlink: external.py",
    ]

def test_registration_copy_cannot_bypass_the_digest_ledger(tmp_path):
    rows=read(ROOT/'docs/reproducibility/runtime_registrations.json');source=ROOT/rows[0]['path']
    copied=tmp_path/'registration.json';copied.write_bytes(source.read_bytes())
    with pytest.raises(ValueError,match='Unregistered'):read_registration(copied)

def test_every_runtime_registration_is_hash_authorized_and_relocatable():
    for row in read(ROOT/'docs/reproducibility/runtime_registrations.json'):
        value=read_registration(ROOT/row['path']);assert value['release_binding']['relocation_only']
        if 'families'in value:
            for family in value['families']:
                assert Path(family['capture']).is_relative_to(ROOT)
                marker=Path(family['capture'])/'COMPLETE.json'
                assert marker.exists()or declared_local_artifact(ROOT,marker)
