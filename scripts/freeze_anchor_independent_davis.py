"""Freeze a disjoint DAVIS validation replication without generator outcomes."""

from hashlib import sha256
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


EXCLUDE = {
    'bike-packing', 'blackswan', 'boat', 'bus', 'camel',
    'car-roundabout', 'car-shadow', 'cows', 'lucia',
}
SALT = 'TCE-3915-independent-20261207'
VALIDATION = 'DAVIS/ImageSets/2017/val.txt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as bundle:
        split = bundle.read(VALIDATION)
        eligible = set(split.decode('utf-8').split()) - EXCLUDE
        names = sorted(eligible, key=lambda name: sha256(f'{SALT}/{name}'.encode()).digest())[:12]
        assert len(names) == 12
        selection = {'probe': names[:4], 'calibration': names[4:8], 'heldout': names[8:]}
        args.destination.mkdir()
        records = {}
        for name in names:
            member = f'DAVIS/JPEGImages/480p/{name}/00000.jpg'
            data = bundle.read(member)
            output = args.destination / f'{name}.png'
            with Image.open(BytesIO(data)) as image:
                image.convert('RGB').save(output)
            records[name] = {'source_member': member, 'jpeg_sha256': sha256(data).hexdigest(),
                             'png_sha256': sha256(output.read_bytes()).hexdigest()}
    manifest = dict(archive=args.archive.name, validation_list_sha256=sha256(split).hexdigest(),
                    selection_salt=SALT, excluded_scenes=sorted(EXCLUDE), partitions=selection, references=records,
                    fixed_protocol={'seed': 123, 'steps': 8, 'frames': 49, 'height': 480, 'width': 720,
                                    'target_frame': 24, 'probe_pairs': 4, 'guidance': 6.0, 'lpips_margin': 0.0})
    (args.destination / 'replication_design.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(selection, indent=2))


if __name__ == '__main__':
    main()
