"""Compare two frozen SSv2 examples with a verified split-archive mirror."""
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile


class VerifiedParts(io.RawIOBase):
    """Read ordered archive parts while checking each part's size and digest."""
    def __init__(self, directory, entries):
        self.directory = directory
        self.entries = entries
        self.index = 0
        self.file = None
        self.digest = None
        self.count = 0

    def readable(self):
        return True

    def read(self, size=-1):
        if size < 0:
            raise ValueError('An explicit read size is required for the large archive')
        chunks = []
        while size and self.index < len(self.entries):
            entry = self.entries[self.index]
            if self.file is None:
                self.file = (self.directory / Path(entry['path']).name).open('rb')
                self.digest = sha256()
                self.count = 0
            chunk = self.file.read(size)
            if chunk:
                self.digest.update(chunk)
                self.count += len(chunk)
                chunks.append(chunk)
                size -= len(chunk)
                continue
            self.file.close()
            self.file = None
            if self.count != entry['size'] or self.digest.hexdigest() != entry['sha256']:
                raise RuntimeError(f'Archive part failed verification: {entry["path"]}')
            print(f'Verified part {self.index + 1}/{len(self.entries)}', flush=True)
            self.index += 1
        return b''.join(chunks)

    def finish(self):
        while self.read(8 * 1024 * 1024):
            pass
        if self.index != len(self.entries):
            raise RuntimeError('Not all archive parts were verified')


def main():
    parts, manifest_path, mapping_path, output = map(Path, sys.argv[1:5])
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
    entries = manifest['files']
    assert [entry['path'] for entry in entries] == [f'videos/20bn-something-something-v2-{i:02d}' for i in range(20)]
    by_name = {f'{row["original_video_id"]}.webm': row for row in mapping['records']}
    assert len(by_name) == len(mapping['records']) == 2
    output.mkdir(parents=True, exist_ok=False)
    source = VerifiedParts(parts, entries)
    results = []
    with tarfile.open(fileobj=source, mode='r|gz') as archive:
        for member in archive:
            name = Path(member.name).name
            if name not in by_name:
                continue
            if not member.isfile() or any(row['original_video_id'] == by_name[name]['original_video_id'] for row in results):
                raise RuntimeError(f'Unexpected or duplicate video archive member: {name}')
            if member.size > 20 * 1024 * 1024:
                raise RuntimeError(f'Unexpectedly large video archive member: {name}')
            with archive.extractfile(member) as video:
                data = video.read()
            row = by_name[name]
            video_hash = sha256(data).hexdigest()
            target = output / name
            target.write_bytes(data)
            results.append({'sample_id': row['sample_id'], 'original_video_id': row['original_video_id'],
                            'archive_member': member.name, 'size_bytes': len(data),
                            'archive_video_sha256': video_hash,
                            'derived_video_sha256': row['derived_video_sha256'],
                            'identical_to_derived_video': video_hash == row['derived_video_sha256']})
            print(f'Found {name}: same bytes={results[-1]["identical_to_derived_video"]}', flush=True)
    source.finish()
    if len(results) != 2:
        raise RuntimeError(f'Expected two target videos, found {len(results)}')
    result = {'source_repository': manifest['repository'], 'source_revision': manifest['revision'],
              'part_sha256_verified': len(entries), 'records': results,
              'scope': 'Byte comparison between two independently hosted archive representations; not an official-origin certificate.'}
    (output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('Comparison complete.', flush=True)


if __name__ == '__main__':
    main()
