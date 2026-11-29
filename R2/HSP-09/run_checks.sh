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
run verify_coded_lift.py > finite_checks.json
run verify_odd_lift.py > odd_lift_checks.json
run verify_odd_lift_independent.py > odd_lift_independent_checks.json
for expected in "$root"/reference/*; do
    name=${expected##*/}
    cmp "$name" "$expected"
    [ -z "$dest" ] || cp -- "$name" "$dest/"
    printf 'Matched %s\n' "$name"
done
