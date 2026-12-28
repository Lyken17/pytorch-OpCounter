#!/usr/bin/env bash
set -euo pipefail

case "$*" in
    ""|--build-only) ;;
    *) echo "Usage: bash build.sh [--build-only]" >&2; exit 2 ;;
esac

rm -rf build/ dist/
# Keep the same version when the wheel build starts in a later minute.
export THOP_BUILD_TIMESTAMP="$(date -u +%y%m%d%H%M)"
python -m build
python tests/check_dist.py
python -m twine check dist/*
if [[ $# == 0 ]]; then
    python -m twine upload dist/*
fi
