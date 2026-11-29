#!/bin/sh
set -eu
if [ "$#" -gt 1 ]; then
    echo "Usage: sh run_checks.sh [results-directory]" >&2
    exit 2
fi
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python=${PYTHON:-python3}
python=$("$python" -c 'import sys; print(sys.executable)')
"$python" -c 'import sys; sys.exit(0 if __debug__ else "Run with Python assertions enabled.")'
dest=''
if [ "$#" -eq 1 ]; then
    mkdir -p -- "$1"
    dest=$(CDPATH= cd -- "$1" && pwd)
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp "$root"/scripts/*.py "$work"/
cd "$work"
run() { "$python" "$@"; }
run HSP_12_Certificate_Verifier.py --truth-table > discrete_certificate.json
run HSP_12_Combined_Surrogate_Verifier.py
run recount_selector.py > recount.json
run check_boolean_face_independent.py > core_boolean_faces.json
run check_envelope_algebra.py
for expected in "$root"/reference/*; do
    name=${expected##*/}
    cmp "$name" "$expected"
    [ -z "$dest" ] || cp -- "$name" "$dest/"
    printf 'Matched %s\n' "$name"
done
