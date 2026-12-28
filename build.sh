#!/usr/bin/env bash
set -euo pipefail

case "$*" in
    ""|--build-only) ;;
    *) echo "Usage: bash build.sh [--build-only]" >&2; exit 2 ;;
esac

if [[ $# == 0 ]]; then
    THOP_RELEASE_TAG="$(git describe --tags --exact-match --match 'v[0-9]*' HEAD)"
fi
rm -rf build/ dist/
python -m build
python tests/check_dist.py "${THOP_RELEASE_TAG-}"
python -m twine check dist/*
if [[ $# == 0 ]]; then
    python -m twine upload dist/*
fi
