"""Rescore all saved paired-panel target frames with upstream LPIPS-Alex."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import lpips
from PIL import Image
import torch
import torchvision
from torchvision.transforms.functional import pil_to_tensor


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tensor(path):
    with Image.open(path) as image:
        return pil_to_tensor(image.convert('RGB')).unsqueeze(0).float().div(127.5).sub(1)


def state_digest(model):
    hashed = sha256()
    for key, value in sorted(model.state_dict().items()):
        hashed.update(key.encode('utf-8'))
        hashed.update(str(tuple(value.shape)).encode('ascii'))
        hashed.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hashed.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    result_path = args.run / 'results.json'
    result = json.loads(result_path.read_text(encoding='utf-8'))
    audit = json.loads(args.audit.read_text(encoding='utf-8'))
    assert result['state'] == 'complete' and len(result['rows']) == 108
    assert audit['results_sha256'] == digest(result_path) and audit['generation_count'] == 108
    model = lpips.LPIPS(net='alex', version='0.1', verbose=False).cpu().eval()
    model_hash = state_digest(model)
    scores = []
    with torch.inference_mode():
        for row in result['rows']:
            ref = args.run / 'references' / f"{row['source']}.png"
            target = args.run / 'frames' / row['source'] / f"seed{row['seed']}" / row['arm'] / 'frame_24.png'
            assert digest(ref) == row['reference_sha256'] and digest(target) == row['frame_hashes']['24']
            ref_tensor, target_tensor = tensor(ref), tensor(target)
            assert ref_tensor.shape == target_tensor.shape == (1, 3, 480, 720)
            rescored = float(model(ref_tensor, target_tensor).item())
            error = abs(rescored-row['lpips'])
            if error >= 1e-6:
                raise AssertionError((row['source'], row['seed'], row['arm'], row['lpips'], rescored))
            scores.append({'source': row['source'], 'seed': row['seed'], 'arm': row['arm'],
                           'original': row['lpips'], 'recomputed': rescored, 'absolute_error': error,
                           'reference_sha256': digest(ref), 'target_sha256': digest(target)})
    assert len({(row['source'], row['seed'], row['arm']) for row in scores}) == 108
    report = {'method': 'upstream lpips.LPIPS Alex v0.1, separate torchvision/PIL preprocessing',
              'device': 'cpu', 'lpips_version': version('lpips'), 'torch_version': torch.__version__,
              'torchvision_version': torchvision.__version__, 'model_state_sha256': model_hash,
              'results_sha256': digest(result_path), 'scores': scores,
              'max_absolute_error': max(row['absolute_error'] for row in scores),
              'scope': 'Separate API and preprocessing; both scoring paths use the same LPIPS model family.'}
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'scores'}, indent=2))


if __name__ == '__main__':
    main()
