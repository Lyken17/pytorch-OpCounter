"""Exercise the release and development paths without tagging the working repo."""
from pathlib import Path
import subprocess
import sys
import tempfile


with tempfile.TemporaryDirectory() as tmp:
    repo = Path(tmp) / "repo"

    def run(*args):
        subprocess.run(args, cwd=repo, check=True)

    subprocess.run(["git", "clone", "--quiet", "--no-tags", "--local", ".", repo], check=True)
    run("git", "tag", "release-2026-12-28")
    run("git", "tag", "v1.2.3")
    # The default build creates an sdist and then builds the wheel from it.
    run(sys.executable, "-m", "build")
    run(sys.executable, "tests/check_dist.py", "v1.2.3")
    run("git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
        "commit", "--quiet", "--allow-empty", "-m", "Development commit")
    run(sys.executable, "-m", "build", "--wheel", "--outdir", "dev")
    wheel, = (repo / "dev").glob("*.whl")
    assert wheel.name.startswith("thop-1.2.4.dev1+g"), wheel.name
