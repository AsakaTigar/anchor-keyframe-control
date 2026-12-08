"""Prepare and verify the fixed SSv2 panel's first-frame PNGs from an authorized shard."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--design', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    design = json.loads(args.design.read_text(encoding='utf-8'))
    if digest(args.archive) != design['archive_sha256']:
        raise ValueError('Input shard SHA-256 differs from the frozen design')
    names = design['sources']
    if len(names) != 27 or len(set(names)) != 27 or set(names) != set(design['references']):
        raise ValueError('Expected 27 distinct frozen sources')
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ssv2-refs-', dir=args.output.parent) as directory:
        temporary = Path(directory) / 'refs'
        temporary.mkdir()
        with tarfile.open(args.archive) as archive:
            members = archive.getmembers()
            for name in names:
                if Path(name).name != name:
                    raise ValueError(f'Invalid source identifier: {name!r}')
                record = design['references'][name]
                member_name = record['source_member']
                relative = PurePosixPath(member_name)
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError(f'Invalid archive member: {member_name!r}')
                matching = [member for member in members if member.name == member_name and member.isfile()]
                if len(matching) != 1:
                    raise ValueError(f'Expected one regular video member: {member_name!r}')
                with archive.extractfile(matching[0]) as video:
                    raw = video.read()
                if sha256(raw).hexdigest() != record['video_sha256']:
                    raise ValueError(f'Video hash mismatch: {name}')
                output = temporary / f'{name}.png'
                subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', 'pipe:0',
                                '-frames:v', '1', '-f', 'image2', '-c:v', 'png', str(output)],
                               input=raw, check=True)
                if digest(output) != record['png_sha256']:
                    raise ValueError(f'PNG differs for {name}; check FFmpeg version and decoding environment')
        temporary.rename(args.output)
    print(f'Prepared {len(names)} hash-verified reference frames in {args.output}')


if __name__ == '__main__':
    main()
