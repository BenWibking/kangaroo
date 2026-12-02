from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import pytest

from scripts import sky_map_openzl as helper


@pytest.fixture
def codec(tmp_path: Path) -> str:
    real = os.environ.get("KANGAROO_TEST_ZLI") or shutil.which("zli")
    if real:
        return real
    fake = tmp_path / "zli"
    fake.write_text(f"#!{sys.executable}\n" + """
import sys
import zlib
from pathlib import Path

command, *args = sys.argv[1:]
source, flag, dest = args[-3:]
assert flag == '-o'
if command == 'compress':
    assert args[:-3] == ['--strict', '--profile', 'le-u64', '--level', '6', '--chunk-size', '16MiB']
    result = zlib.compress(Path(source).read_bytes())
else:
    assert command == 'decompress'
    result = zlib.decompress(Path(source).read_bytes())
Path(dest).write_bytes(result)
""", encoding="utf-8")
    fake.chmod(0o755)
    return str(fake)


@pytest.mark.parametrize("both", [False, True])
def test_round_trip(tmp_path: Path, codec: str, both: bool) -> None:
    source, bundle, restored = (tmp_path / name for name in ("sky.npz", "sky.zip", "restored.npz"))
    # Include signed zero and a nondefault NaN payload to test bit preservation.
    pixels = np.array([0, 0x8000000000000000, 0x7FF8000000001234], dtype="<u8").view("<f8")
    keys = sorted(helper.MAP_MEMBERS)
    fields = {keys[0][:-4]: np.resize(pixels, 12)}
    if both:
        fields[keys[1][:-4]] = np.arange(12, dtype="<f8")
    np.savez_compressed(source, ordering="RING", nside=1, **fields, observer_xyz_cm=[1., 2., 3.])

    assert helper.main(["compress", str(source), str(bundle), "--zli", codec]) == 0
    with zipfile.ZipFile(bundle) as z:
        assert z.getinfo(keys[0] + ".zl").compress_type == zipfile.ZIP_STORED
    assert helper.main(["decompress", str(bundle), str(restored), "--zli", codec]) == 0
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(restored) as actual:
        assert actual.namelist() == original.namelist()
        for name in original.namelist():
            assert actual.read(name) == original.read(name)


def test_bad_checksum_does_not_replace_output(tmp_path: Path, codec: str, capsys) -> None:
    source, bundle, tampered, restored = (tmp_path / name for name in ("sky.npz", "sky.zip", "bad.zip", "out.npz"))
    key = min(helper.MAP_MEMBERS)
    np.savez(source, **{key[:-4]: np.arange(12, dtype="<f8")})
    helper.main(["compress", str(source), str(bundle), "--zli", codec])
    with zipfile.ZipFile(bundle) as src, zipfile.ZipFile(tampered, "w") as dst:
        for name in src.namelist():
            content = src.read(name)
            if name == helper.MANIFEST:
                manifest = json.loads(content)
                manifest["maps"][key] ^= 1
                content = json.dumps(manifest).encode()
            dst.writestr(name, content)
    restored.write_bytes(b"keep me")
    with pytest.raises(SystemExit) as exc:
        helper.main(["decompress", str(tampered), str(restored), "--force", "--zli", codec])
    assert exc.value.code == 1
    assert "checksum mismatch" in capsys.readouterr().err
    assert restored.read_bytes() == b"keep me"
    assert not list(tmp_path.glob(".out.npz.*"))


def test_refuses_existing_output_and_source_alias(tmp_path: Path, codec: str, capsys) -> None:
    source, dest = tmp_path / "sky.npz", tmp_path / "sky.zip"
    source.write_bytes(b"input")
    dest.write_bytes(b"output")
    with pytest.raises(SystemExit) as exc:
        helper.main(["compress", str(source), str(dest), "--zli", codec])
    assert exc.value.code == 1
    assert "already exists" in capsys.readouterr().err
    assert dest.read_bytes() == b"output"
    dest.unlink()
    os.link(source, dest)
    with pytest.raises(SystemExit) as exc:
        helper.main(["compress", str(source), str(dest), "--force", "--zli", codec])
    assert exc.value.code == 1
    assert "same file" in capsys.readouterr().err
    assert source.read_bytes() == b"input"


def test_rejects_non_float64_map(tmp_path: Path, codec: str, capsys) -> None:
    source, bundle = tmp_path / "sky.npz", tmp_path / "sky.zip"
    np.savez(source, **{min(helper.MAP_MEMBERS)[:-4]: np.arange(12, dtype="<f4")})
    with pytest.raises(SystemExit) as exc:
        helper.main(["compress", str(source), str(bundle), "--zli", codec])
    assert exc.value.code == 1
    assert "little-endian float64" in capsys.readouterr().err
    assert not bundle.exists()
