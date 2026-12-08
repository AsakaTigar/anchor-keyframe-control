"""Re-evaluate saved SSv2 frame pairs with the upstream LPIPS API on CPU.

This is a separate preprocessing and invocation path from anchor.metrics;
the LPIPS package and its pretrained AlexNet weights are still shared method
dependencies. Each input is checked against the original run manifest.
"""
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
        return pil_to_tensor(image.convert('RGB')).unsqueeze(0).float().div(127.5).sub(1.0)


def state_digest(model):
    hashed = sha256()
    for key, value in sorted(model.state_dict().items()):
        hashed.update(key.encode('utf-8'))
        hashed.update(str(tuple(value.shape)).encode('ascii'))
        hashed.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hashed.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result_path = args.run / 'results.json'
    result = json.loads(result_path.read_text(encoding='utf-8'))
    assert result['interface'] == 'concat' and len(result['rows']) == 4
    model = lpips.LPIPS(net='alex', version='0.1', verbose=False).cpu().eval()
    model_hash = state_digest(model)
    scores = []
    with torch.inference_mode():
        for row in result['rows']:
            root = args.run / row['source'] / row['arm']
            ref = root / 'reference.png'
            frame = root / '24.png'
            assert digest(ref) == row['reference_sha256']
            assert digest(frame) == row['frame_hashes']['24']
            ref_tensor, frame_tensor = tensor(ref), tensor(frame)
            assert ref_tensor.shape == frame_tensor.shape
            value = float(model(ref_tensor, frame_tensor).item())
            error = abs(value - row['lpips'])
            assert error < 1e-6, (row['source'], row['arm'], value, row['lpips'])
            scores.append({'source': row['source'], 'arm': row['arm'],
                           'original': row['lpips'], 'recomputed': value,
                           'absolute_error': error, 'reference_sha256': digest(ref),
                           'target_sha256': digest(frame), 'shape': list(ref_tensor.shape)})
    assert len({(row['source'], row['arm']) for row in scores}) == 4
    report = {'method': 'upstream lpips.LPIPS Alex v0.1, separate torchvision/PIL preprocessing',
              'device': 'cpu', 'lpips_version': version('lpips'),
              'torch_version': torch.__version__, 'torchvision_version': torchvision.__version__,
              'model_state_sha256': model_hash, 'scores': scores,
              'max_absolute_error': max(row['absolute_error'] for row in scores),
              'results_sha256': digest(result_path)}
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
