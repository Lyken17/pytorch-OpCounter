"""Check the artifacts produced by the release build before upload."""
from email.parser import BytesHeaderParser
from pathlib import Path
import re
import sys
import tarfile
import zipfile

wheel, = Path("dist").glob("*.whl")
source, = Path("dist").glob("*.tar.gz")
root = source.name.removesuffix(".tar.gz")
version = root.removeprefix("thop-")
release_tag = sys.argv[1] if len(sys.argv) > 1 else ""
if release_tag and (
    not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", release_tag) or release_tag != f"v{version}"
):
    sys.exit(f"Expected a stable vX.Y.Z tag matching thop {version}, got {release_tag!r}")

with tarfile.open(source) as archive, zipfile.ZipFile(wheel) as binary:
    metadata = binary.read(f"{root}.dist-info/METADATA")
    pkg_info = archive.extractfile(f"{root}/PKG-INFO").read()
    for data in (metadata, pkg_info):
        headers = BytesHeaderParser().parsebytes(data)
        if headers["Name"] != "thop" or headers["Version"] != version:
            sys.exit(f"Metadata does not match {root}")
    if not wheel.name.startswith(root + "-"):
        sys.exit(f"Wheel {wheel.name} does not match {source.name}")
    for path in Path("thop").rglob("*.py"):
        member = archive.extractfile(f"{root}/{path.as_posix()}")
        assert member.read() == binary.read(path.as_posix()) == path.read_bytes()
