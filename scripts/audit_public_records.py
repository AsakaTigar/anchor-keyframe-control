"""Recompute reported classifier and guard decisions from public numeric records.

This checks recorded source summaries and LPIPS pairs; it does not regenerate
videos or independently recompute embeddings and frame-level LPIPS.
"""
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from anchor.classify import classify_regime
from anchor.guard import guard_decision

for stem in ('independent_davis', 'animal_12step', 'animal_12step_seed42'):
    result = json.loads((root / 'docs' / (stem + '_results.json')).read_text(encoding='utf-8'))
    expected = json.loads((root / 'docs' / (stem + '_audit.json')).read_text(encoding='utf-8'))
    design = json.loads((root / 'docs' / (stem + '_design.json')).read_text(encoding='utf-8'))
    probe = result['probe']
    partitions = design['partitions']
    for field, split in (('probe_sources', 'probe'), ('guard_sources', 'calibration'),
                         ('heldout_sources', 'heldout')):
        assert probe[field] == partitions[split]
    for name, reference in design['references'].items():
        assert result['manifest']['input_sha256'][name] == reference['png_sha256']
    rows = probe['per_source']
    assert [row['source'] for row in rows] == partitions['probe']
    sigma = float(np.sqrt(np.mean(np.square([row['sigma_null_seed_pair'] for row in rows]))))
    np.testing.assert_allclose(sigma, probe['sigma_probe'], rtol=0, atol=1e-12)
    decision = classify_regime(np.array([row['R'] for row in rows]),
                               np.array([row['S'] for row in rows]), sigma_probe=sigma,
                               level=0.95, B=10000, seed=2027, min_sources=3)
    assert decision.regime.value == probe['regime'] == expected['audit']['regime']
    for key in ('R_lo', 'R_hi', 'S_lo', 'S_hi', 'h'):
        np.testing.assert_allclose(getattr(decision, key), probe[key], rtol=0, atol=1e-12)
    guard = result['guard']
    if guard['rows']:
        rows = guard['rows']
        assert [row['source'] for row in rows] == partitions['calibration']
        for row in rows:
            np.testing.assert_allclose(row['delta_lpips'],
                                       row['candidate']['anchor_lpips'] - row['native']['anchor_lpips'])
        computed = guard_decision(np.array([row['candidate']['anchor_lpips'] for row in rows]),
                                  np.array([row['native']['anchor_lpips'] for row in rows]),
                                  sources=np.array(partitions['calibration']), delta_NI=0.0,
                                  level=0.95, B=10000, bootstrap_seed=2027,
                                  candidate_gamma=np.array(result['candidate']['gamma']))
        assert bool(computed.deploy) == guard['deploy'] == expected['audit']['deployed']
        np.testing.assert_allclose(computed.upper_bound, guard['upper_bound'], rtol=0, atol=1e-12)
    else:
        assert not guard['deploy'] and not expected['audit']['guard_executed']
    assert len(result['runs']) == result['timing']['generation_count'] == expected['audit']['runs']
    print(stem, decision.regime.value, expected['disposition'])

interface_design = json.loads((root / 'docs' / 'interface_davis_design.json').read_text(encoding='utf-8'))
interface_records = json.loads((root / 'docs' / 'interface_davis_results.json').read_text(encoding='utf-8'))
for interface, record in interface_records['records'].items():
    rows = {(row['source'], row['arm']): row for row in record['rows']}
    assert len(rows) == 2 * len(interface_design['sources'])
    deltas = {}
    for source in interface_design['sources']:
        native, skip = rows[source, 'native'], rows[source, 'skip']
        assert native['gamma'] == [1.] * interface_design['steps']
        assert skip['gamma'] == ([0.] * interface_design['skip'] +
                                 [1.] * (interface_design['steps'] - interface_design['skip']))
        deltas[source] = skip['lpips'] - native['lpips']
    print('interface_' + interface, 'skip-minus-native LPIPS', deltas)

ssv2_source = json.loads((root / 'docs/ssv2_source_design.json').read_text(encoding='utf-8'))
ssv2_design = json.loads((root / 'docs/interface_ssv2_design.json').read_text(encoding='utf-8'))
ssv2 = json.loads((root / 'docs/interface_ssv2_results.json').read_text(encoding='utf-8'))
assert {row['source']: row['reference_sha256'] for row in ssv2_source['records']} == ssv2_design['sources']
rows = {(row['source'], row['arm']): row for row in ssv2['rows']}
checks = {(row['source'], row['arm']): row for row in ssv2['upstream_lpips_cpu_recheck']['scores']}
assert len(rows) == len(checks) == 2 * len(ssv2_design['sources'])
deltas = {}
for source in ssv2_design['sources']:
    native, skip = rows[source, 'native'], rows[source, 'skip']
    assert native['gamma'] == [1.] * ssv2_design['steps']
    assert skip['gamma'] == ([0.] * ssv2_design['skip'] +
                             [1.] * (ssv2_design['steps'] - ssv2_design['skip']))
    for row in (native, skip):
        check = checks[source, row['arm']]
        assert row['reference_sha256'] == check['reference_sha256']
        assert row['frame_hashes']['24'] == check['target_sha256']
        np.testing.assert_allclose(row['lpips'], check['recomputed'], rtol=0, atol=6e-8)
    deltas[source] = skip['lpips'] - native['lpips']
print('interface_ssv2_concat', 'skip-minus-native LPIPS', deltas)
