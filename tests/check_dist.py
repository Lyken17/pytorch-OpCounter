"""Check the artifacts produced by the release build before upload."""
from pathlib import Path
import tarfile
import zipfile

wheel, = Path("dist").glob("*.whl")
source, = Path("dist").glob("*.tar.gz")
assert wheel.name.startswith(source.name.removesuffix(".tar.gz") + "-")
with tarfile.open(source) as archive, zipfile.ZipFile(wheel) as binary:
    for path in Path("thop").rglob("*.py"):
        member = archive.extractfile(source.name.removesuffix(".tar.gz") + "/" + path.as_posix())
        assert member.read() == binary.read(path.as_posix()) == path.read_bytes()
