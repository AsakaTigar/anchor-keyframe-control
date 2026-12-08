"""Freeze a disjoint 12-step ANCHOR test on animal-named DAVIS sequences."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


ELIGIBLE = ('bear', 'dog-agility', 'dog-gooses', 'dogs-scale', 'elephant', 'flamingo',
            'horsejump-low', 'koala', 'mallard-fly', 'mallard-water', 'rhino', 'sheep', 'varanus-cage')
SALT = 'TCE-3915-12step-animal-training-20261207'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as bundle:
        training = bundle.read('DAVIS/ImageSets/2017/train.txt')
        assert set(ELIGIBLE) <= set(training.decode().split())
        scenes = sorted(ELIGIBLE, key=lambda name: sha256(f'{SALT}/{name}'.encode()).digest())[:8]
        partitions = {'probe': scenes[:3], 'calibration': scenes[3:6], 'heldout': scenes[6:]}
        args.output.mkdir(parents=True)
        records = {}
        for scene in scenes:
            member = f'DAVIS/JPEGImages/480p/{scene}/00000.jpg'
            raw = bundle.read(member)
            local = args.output / f'{scene}.png'
            with Image.open(BytesIO(raw)) as source:
                source.convert('RGB').save(local)
            records[scene] = {'source_member': member, 'jpeg_sha256': sha256(raw).hexdigest(),
                              'png_sha256': sha256(local.read_bytes()).hexdigest()}
        design = {'archive': args.archive.name, 'split': 'DAVIS 2017 training', 'cohort': 'animal-named sequences',
                  'eligibility': ELIGIBLE, 'training_list_sha256': sha256(training).hexdigest(),
                  'selection_salt': SALT, 'partitions': partitions, 'references': records,
                  'fixed_protocol': {'seed': 123, 'steps': 12, 'frames': 49, 'height': 480, 'width': 720,
                                     'target_frame': 24, 'probe_pairs': 4, 'guidance': 6.0, 'lpips_margin': 0.0}}
    (args.output / 'replication_design.json').write_text(json.dumps(design, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(partitions))


if __name__ == '__main__':
    main()
