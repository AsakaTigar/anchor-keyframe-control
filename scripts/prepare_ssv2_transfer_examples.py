"""Recover the two frozen SSv2 first frames from a separately obtained shard."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile


def file_hash(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard', type=Path, help='locally obtained shard_0000.tar')
    parser.add_argument('output', type=Path, help='new directory for the two PNG inputs')
    parser.add_argument('--design', type=Path, default=Path(__file__).resolve().parents[1] /
                        'docs/ssv2_source_design.json')
    args = parser.parse_args()
    design = json.loads(args.design.read_text(encoding='utf-8'))
    actual = file_hash(args.shard)
    if actual != design['archive_sha256']:
        raise ValueError(f'Shard SHA-256 mismatch: expected {design["archive_sha256"]}, got {actual}')
    records = {row['source']: row for row in design['records']}
    with tarfile.open(args.shard) as source:
        members = [entry for entry in source if entry.isfile() and entry.name.endswith('.webm')]
        ids = [Path(entry.name).stem for entry in members]
        if len(ids) != len(set(ids)):
            raise ValueError('The shard contains repeated source IDs')
        chosen = sorted(members, key=lambda entry: sha256(
            (design['salt'] + '/' + Path(entry.name).stem).encode('utf-8')).digest())[:len(records)]
        if {Path(entry.name).stem for entry in chosen} != set(records):
            raise ValueError('The frozen hash-order selection does not match the design')
        args.output.mkdir(parents=True, exist_ok=False)
        for entry in chosen:
            source_id = Path(entry.name).stem
            with source.extractfile(entry) as video:
                payload = video.read()
            if sha256(payload).hexdigest() != records[source_id]['video_sha256']:
                raise ValueError(f'Video SHA-256 mismatch: {source_id}')
            target = args.output / f'{source_id}.png'
            subprocess.run(['ffmpeg', '-v', 'error', '-i', 'pipe:0', '-frames:v', '1',
                            '-f', 'image2', '-c:v', 'png', str(target)], input=payload, check=True)
            actual = file_hash(target)
            if actual != records[source_id]['reference_sha256']:
                raise ValueError(f'PNG SHA-256 mismatch for {source_id}: {actual}; '
                                 'check the FFmpeg/PNG encoder version')
            print(f'{source_id}: {actual}')


if __name__ == '__main__':
    main()
