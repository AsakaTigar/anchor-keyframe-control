"""Audit a completed fixed-source SSv2 paired run and summarize source deltas."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--refs', type=Path, required=True)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.insert(0, str(args.code.resolve()))
    from anchor.bootstrap import bca_interval
    design_bytes = args.design.read_bytes()
    design = json.loads(design_bytes)
    run_file = args.run / 'results.json'
    run = json.loads(run_file.read_text(encoding='utf-8'))
    comparison = json.loads(args.comparison.read_text(encoding='utf-8'))
    design_sha = sha256(design_bytes).hexdigest()
    assert run['state'] == 'complete' and run['manifest']['design_sha256'] == design_sha
    assert comparison['design_sha256'] == design_sha and comparison['all_identical']
    assert comparison['part_sha256_verified'] == 20
    assert [row['sample_id'] for row in comparison['records']] == design['sources']
    assert all(row['archive_video_sha256'] == design['references'][row['sample_id']]['video_sha256']
               for row in comparison['records'])
    names, protocol = design['sources'], design['fixed_protocol']
    seeds, arms = protocol['seeds'], ('native', 'skip4')
    assert len(names) == 27 and seeds == [42, 123] and len(run['rows']) == 108
    rows = {(row['source'], row['seed'], row['arm']): row for row in run['rows']}
    expected_keys = {(name, seed, arm) for name in names for seed in seeds for arm in arms}
    assert len(rows) == 108 and set(rows) == expected_keys
    metrics = []
    for name in names:
        original_ref = args.refs / f'{name}.png'
        resized_ref = args.run / 'references' / f'{name}.png'
        assert digest(original_ref) == design['references'][name]['png_sha256']
        with Image.open(original_ref) as source, Image.open(resized_ref) as saved:
            expected = source.convert('RGB').resize((720, 480), Image.Resampling.LANCZOS)
            assert expected.tobytes() == saved.convert('RGB').tobytes()
        paired = []
        for seed in seeds:
            for arm in arms:
                row = rows[name, seed, arm]
                row_dir = args.run / 'frames' / name / f'seed{seed}' / arm
                assert json.loads((row_dir / 'row.json').read_text(encoding='utf-8')) == row
                assert row['design_sha256'] == design_sha and row['reference_sha256'] == digest(resized_ref)
                expected_gamma = [1]*12 if arm == 'native' else [0]*4+[1]*8
                assert row['gamma'] == expected_gamma
                assert set(row['frame_hashes']) == {str(i) for i in (0, 8, 16, 24, 32, 40, 48)}
                for index, expected_sha in row['frame_hashes'].items():
                    assert digest(row_dir / f'frame_{int(index):02d}.png') == expected_sha
                assert np.isfinite(row['lpips']) and row['lpips'] >= 0
            native, skip = rows[name, seed, 'native']['lpips'], rows[name, seed, 'skip4']['lpips']
            paired.append(float(skip-native))
        metrics.append({'source': name, 'seed_deltas': paired, 'source_mean_delta': float(np.mean(paired))})
    differences = np.array([row['source_mean_delta'] for row in metrics])
    lo, hi, point = bca_interval(differences, level=0.95, B=10000, seed=2027)
    report = {'design_sha256': design_sha, 'results_sha256': digest(run_file),
              'archive_comparison_sha256': digest(args.comparison), 'source_count': 27,
              'seeds_per_source': 2, 'generation_count': 108,
              'source_mean_delta': float(point), 'bca_95_interval': [float(lo), float(hi)],
              'win_tie_loss': [int((differences < 0).sum()), int((differences == 0).sum()),
                               int((differences > 0).sum())],
              'per_source': metrics,
              'scope': ('Arithmetic, selection and saved-file audit only; no inference re-execution or LPIPS '
                        'rescoring. One-shard, two-seed fixed-schedule panel; not the historical experiment.')}
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'per_source'}, indent=2))


if __name__ == '__main__':
    main()
