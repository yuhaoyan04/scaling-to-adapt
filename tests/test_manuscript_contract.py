"""Check the manuscript against the released scaling inputs."""

from world_model_icl.paths import project_root
from world_model_icl.json_io import read_json as read

ROOT = project_root()


def test_manuscript_mg_prediction_and_navigation_cover_the_same_fourteen_budgets():
    """Guard the shared paper budget scope and the end of every C.5 curve."""
    import csv

    results = ROOT / 'data/experiment_result'
    packet = read(results / 'provenance/SCALING_STRICT_MINIMUM_ACCURACY.json')
    test_compute = {float(r['actual_C']) for r in packet['rows'] if r['environment'] == 'MG'}
    budgets = {float(r['C']) for r in packet['rows'] if r['environment'] == 'MG'}
    assert len(budgets) == 14
    assert 1.236e12 not in budgets and max(budgets) == 2.4576e16

    with (ROOT / 'paper/figures/navigation_mg_compute.csv').open() as stream:
        assert {float(r['actual_C']) for r in csv.DictReader(stream)} == test_compute
    with (results / 'tables/scaling_core/MG_isoflops.csv').open() as stream:
        assert {float(r['C']) for r in csv.DictReader(stream)} == budgets
    with (results / 'tables/scaling_core/mg_navigation.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 126
    assert {(float(r['C']), int(r['K']), r['arm']) for r in rows} == {
        (budget, context, arm)
        for budget in budgets
        for context in (0, 64, 256)
        for arm in ('scalar_cem', 'oracle_cem', 'oracle_h1')
    }
    assert all(r['split'] == 'test' and int(r['episodes']) == 320 for r in rows)

    # The appendix extends the same checkpoints to seven additional context sizes.
    with (ROOT / 'paper/figures/mg_navigation_contexts.csv').open() as stream:
        appendix = list(csv.DictReader(stream))
    cell = lambda row: (float(row['C']), int(row['K']), row['arm'])
    by_cell = {cell(row): row for row in appendix}
    assert len(appendix) == len(by_cell) == 420
    assert set(by_cell) == {
        (budget, context, arm)
        for budget in budgets
        for context in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
        for arm in ('scalar_cem', 'oracle_cem', 'oracle_h1')
    }
    wm_by_budget = {
        float(row['C']): row['WM_SHA']
        for row in packet['rows'] if row['environment'] == 'MG'
    }
    for row in appendix:
        assert row['split'] == 'test'
        assert row['WM_SHA'] == wm_by_budget[float(row['C'])]
        assert int(row['episodes']) == 320
        assert int(row['successes']) / 320 == float(row['SR'])
    for row in rows:
        assert float(by_cell[cell(row)]['SR']) == float(row['SR'])
