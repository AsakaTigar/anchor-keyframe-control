"""Run a frozen 27-source, two-seed paired CogVideoX SSv2 panel.

Rows are saved atomically as individual directories. A restart validates all
completed rows against the frozen design and resumes missing generations.
The results are a new fixed-schedule comparison, not the historical SSv2 run.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time


def digest(path):
    h = sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)


def expected_row_dir(output, source, seed, arm):
    return output / 'frames' / source / f'seed{seed}' / arm


def validate_row(path, design, design_hash, source, seed, arm):
    row = json.loads((path / 'row.json').read_text(encoding='utf-8'))
    assert (row['design_sha256'], row['source'], row['seed'], row['arm']) == (design_hash, source, seed, arm)
    protocol = design['fixed_protocol']
    expected = ([0]*protocol['skip'] + [1]*(protocol['steps']-protocol['skip'])
                if arm == 'skip4' else [1]*protocol['steps'])
    assert row['gamma'] == expected
    assert sorted(row['frame_hashes']) == ['0', '16', '24', '32', '40', '48', '8']
    for index, expected_sha in row['frame_hashes'].items():
        assert digest(path / f'frame_{int(index):02d}.png') == expected_sha
    assert digest(path.parents[3] / 'references' / f'{source}.png') == row['reference_sha256']
    assert len(row['video_pixel_sha256']) == 64 and math.isfinite(row['lpips']) and row['lpips'] >= 0
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--refs', type=Path, required=True)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--expected-design-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design_hash = digest(args.design)
    if design_hash != args.expected_design_sha256:
        parser.error('Frozen design hash differs')
    design = json.loads(args.design.read_text(encoding='utf-8'))
    protocol = design['fixed_protocol']
    names = design['sources']
    assert len(names) == len(set(names)) == 27 and set(names) == set(design['references'])
    assert protocol['seeds'] == [42, 123] and (protocol['steps'], protocol['skip']) == (12, 4)
    assert (protocol['frames'], protocol['target_frame'], protocol['height'], protocol['width']) == (49, 24, 480, 720)
    for source in names:
        assert Path(source).name == source and digest(args.refs / f'{source}.png') == design['references'][source]['png_sha256']

    import numpy as np
    from PIL import Image
    import torch
    import diffusers
    import transformers
    sys.path.insert(0, str(args.code.resolve()))
    from anchor.interior_contract import InteriorContract
    from anchor.metrics import LPIPSMetric
    from diffusers import CogVideoXImageToVideoPipeline

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    configs = ('model_index.json', 'transformer/config.json', 'vae/config.json', 'scheduler/scheduler_config.json')
    manifest = {'design_sha256': design_hash, 'runner_sha256': digest(Path(__file__).resolve()),
                'contract_sha256': digest(args.code / 'anchor/interior_contract.py'),
                'metric_code_sha256': digest(args.code / 'anchor/metrics.py'),
                'model_configs': {name: digest(args.model / name) for name in configs},
                'model_weights': {str(path.relative_to(args.model)): digest(path)
                                  for path in sorted(args.model.rglob('*.safetensors'))},
                'environment': {'torch': torch.__version__, 'diffusers': diffusers.__version__,
                                'transformers': transformers.__version__, 'gpu': torch.cuda.get_device_name(0)},
                'scope': 'Fixed skip-4 versus relocated all-on, not the historical SSv2 experiment.'}
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text(encoding='utf-8')) == manifest, 'Resume environment or files differ'
    else:
        assert not any(args.output.iterdir()), 'Existing output directory has no matching manifest'
        write_json(manifest_path, manifest)

    all_jobs = [(name, seed, arm) for name in names for seed in protocol['seeds'] for arm in ('native', 'skip4')]
    rows = []
    for source, seed, arm in all_jobs:
        row_dir = expected_row_dir(args.output, source, seed, arm)
        if row_dir.exists():
            rows.append(validate_row(row_dir, design, design_hash, source, seed, arm))
    print(f'Validated {len(rows)}/{len(all_jobs)} previously completed paired generations', flush=True)
    if len(rows) == len(all_jobs):
        write_json(args.output / 'results.json', {'state': 'complete', 'manifest': manifest, 'rows': rows})
        return

    print('Loading the frozen CogVideoX pipeline', flush=True)
    pipe = CogVideoXImageToVideoPipeline.from_pretrained(str(args.model), local_files_only=True,
                                                         use_safetensors=True, torch_dtype=torch.float16)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    contract = InteriorContract(pipe=pipe, p=protocol['target_frame'], frames=protocol['frames'], steps=protocol['steps'])
    metric = LPIPSMetric(net='alex', device='cpu')
    for source, seed, arm in all_jobs:
        destination = expected_row_dir(args.output, source, seed, arm)
        if destination.exists():
            continue
        with Image.open(args.refs / f'{source}.png') as raw:
            reference = raw.convert('RGB').resize((protocol['width'], protocol['height']), Image.Resampling.LANCZOS)
        reference_dir = args.output / 'references'
        reference_dir.mkdir(exist_ok=True)
        reference_path = reference_dir / f'{source}.png'
        with tempfile.NamedTemporaryFile(dir=reference_dir, suffix='.png', delete=False) as temp:
            temporary_reference = Path(temp.name)
        reference.save(temporary_reference)
        if reference_path.exists():
            assert digest(reference_path) == digest(temporary_reference), 'Resized reference differs on resume'
            temporary_reference.unlink()
        else:
            temporary_reference.replace(reference_path)
        schedule = np.ones(protocol['steps'], dtype=np.float32)
        if arm == 'skip4':
            schedule[:protocol['skip']] = 0
        contract.begin(schedule)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with torch.no_grad():
            result = pipe(prompt=protocol['prompt'], image=reference, height=protocol['height'],
                          width=protocol['width'], num_frames=protocol['frames'],
                          num_inference_steps=protocol['steps'], guidance_scale=protocol['guidance'],
                          output_type='pil', generator=torch.Generator(device='cpu').manual_seed(seed))
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        contract.verify()
        frames = [image.convert('RGB') for image in result.frames[0]]
        pixels = np.stack([np.asarray(image) for image in frames])
        assert pixels.shape == (49, 480, 720, 3)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(tempfile.mkdtemp(prefix=f'.{arm}.partial-', dir=destination.parent))
        frame_hashes = {}
        for index in (0, 8, 16, 24, 32, 40, 48):
            saved = temp_dir / f'frame_{index:02d}.png'
            frames[index].save(saved)
            frame_hashes[str(index)] = digest(saved)
        row = {'design_sha256': design_hash, 'source': source, 'seed': seed, 'arm': arm,
               'gamma': schedule.astype(int).tolist(), 'reference_sha256': digest(reference_path),
               'frame_hashes': frame_hashes, 'video_pixel_sha256': sha256(pixels.tobytes()).hexdigest(),
               'lpips': float(metric(reference, frames[protocol['target_frame']])),
               'seconds': elapsed, 'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
               'peak_reserved_bytes': int(torch.cuda.max_memory_reserved())}
        write_json(temp_dir / 'row.json', row)
        if destination.exists():
            raise FileExistsError(f'Concurrent run created {destination}')
        os.rename(temp_dir, destination)
        validate_row(destination, design, design_hash, source, seed, arm)
        rows.append(row)
        write_json(args.output / 'results.json', {'state': 'running', 'manifest': manifest, 'rows': rows})
        print(f'Completed {len(rows)}/{len(all_jobs)}: {source} seed={seed} {arm}, {elapsed:.1f}s', flush=True)
        del result, pixels, frames
        torch.cuda.empty_cache()
    contract.close()
    write_json(args.output / 'results.json', {'state': 'complete', 'manifest': manifest, 'rows': rows})
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
