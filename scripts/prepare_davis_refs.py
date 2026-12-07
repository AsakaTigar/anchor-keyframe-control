#!/usr/bin/env python3
"""Extract the eight verified first frames for the archived interior experiment."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('davis_zip', type=Path, help='official DAVIS 2017 TrainVal 480p archive')
    parser.add_argument('output', type=Path, help='new output directory for the eight PNG references')
    args = parser.parse_args()
    reference_map = Path(__file__).resolve().parents[1] / 'docs' / 'davis_reference_map.json'
    records = json.loads(reference_map.read_text(encoding='utf-8'))
    prepared = {}
    with ZipFile(args.davis_zip) as archive:
        for name, entry in records.items():
            data = archive.read(entry['davis_path'])
            if sha256(data).hexdigest() != entry['jpeg_sha256']:
                raise ValueError(f'Unexpected source bytes for {entry["davis_path"]}; use the DAVIS 2017 480p TrainVal archive')
            with Image.open(BytesIO(data)) as image:
                rgb = image.convert('RGB')
                if list(rgb.size) != entry['size'] or sha256(rgb.tobytes()).hexdigest() != entry['pixel_sha256']:
                    raise ValueError(f'Decoded RGB mismatch for {name}; check the Pillow/libjpeg build')
                output = BytesIO()
                rgb.save(output, format='PNG')
            prepared[name] = output.getvalue()

    args.output.mkdir(parents=True, exist_ok=False)
    for name, payload in prepared.items():
        (args.output / f'{name}.png').write_bytes(payload)
        exact_container = sha256(payload).hexdigest() == records[name]['png_sha256']
        print(f'{name}: verified source JPEG and exact RGB pixels; archived PNG bytes equal: {exact_container}')


if __name__ == '__main__':
    main()
