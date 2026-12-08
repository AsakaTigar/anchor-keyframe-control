"""Exercise split-archive checking with synthetic, non-video bytes."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tarfile


def test_split_archive_comparison_and_corruption(tmp_path):
    root = Path(__file__).resolve().parents[1]
    archive_path = tmp_path / "source.tar.gz"
    content = {"48037.webm": b"first synthetic video", "167388.webm": b"second synthetic video"}
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, data in {**content, "other.webm": b"ignored"}.items():
            info = tarfile.TarInfo("20bn-something-something-v2/" + name)
            info.size = len(data)
            archive.addfile(info, BytesIO(data))
    data = archive_path.read_bytes()
    parts = tmp_path / "parts"
    parts.mkdir()
    entries = []
    for i in range(20):
        chunk = data[len(data) * i // 20:len(data) * (i + 1) // 20]
        name = f"20bn-something-something-v2-{i:02d}"
        (parts / name).write_bytes(chunk)
        entries.append({"path": "videos/" + name, "size": len(chunk), "sha256": sha256(chunk).hexdigest()})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"repository": "synthetic/test", "revision": "fixture", "files": entries}), encoding="utf-8")
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"records": [
        {"sample_id": "sthv2_" + name[:-5], "original_video_id": name[:-5], "derived_video_sha256": sha256(value).hexdigest()}
        for name, value in content.items()]}), encoding="utf-8")
    script = root / "scripts/compare_ssv2_original_videos.py"
    output = tmp_path / "checked"
    subprocess.run([sys.executable, str(script), str(parts), str(manifest), str(mapping), str(output)],
                   check=True, capture_output=True, text=True)
    report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert report["part_sha256_verified"] == 20
    assert all(row["identical_to_derived_video"] for row in report["records"])
    assert all((output / name).read_bytes() == value for name, value in content.items())

    last_part = parts / "20bn-something-something-v2-19"
    last_part.write_bytes(last_part.read_bytes() + b"corrupt")
    failed = subprocess.run([sys.executable, str(script), str(parts), str(manifest), str(mapping), str(tmp_path / "corrupt")],
                            capture_output=True, text=True)
    assert failed.returncode != 0
    assert "Archive part failed verification" in failed.stderr
