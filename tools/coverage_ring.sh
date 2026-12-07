#!/usr/bin/env bash

# Build an isolated source snapshot and collect coverage from ring_test only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$PWD
ring=${RING_PROTOCOL:-yes}
crc=${CRC32C_DISPATCHER:-cache_miss}
[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
    echo 'Ring coverage requires native ARM64 Linux.' >&2
    exit 1
}
[[ $ring == yes || $ring == no ]] || { echo 'Invalid RING_PROTOCOL' >&2; exit 1; }
[[ $crc == cache_hit || $crc == cache_miss ]] || { echo 'Invalid CRC32C_DISPATCHER' >&2; exit 1; }
jobs=${JOBS:-$(nproc)}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid JOBS' >&2; exit 1; }
report="$root/coverage/ring-$ring"
mkdir -p "$report"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch/source" "$scratch/build"

# Include new tests before they are committed; exclude ignored build products.
git ls-files --cached --others --exclude-standard -z | \
    tar --null -T - -cf - | tar -xf - -C "$scratch/source"
python3 -m venv "$scratch/venv"
"$scratch/venv/bin/python" -m pip install 'gcovr==8.5'
cd "$scratch/source"
bash autogen.sh
cd "$scratch/build"
export CC=${CC:-gcc}
export CFLAGS='-O0 -g --coverage -march=native'
export LDFLAGS='--coverage'
"$scratch/source/configure" --enable-ring-protocol="$ring" --enable-crc32c-dispatcher="$crc"
# configure links temporary conftest.c files with --coverage and then removes
# their sources. Remove only these probe counters before collecting real tests.
find "$scratch/build" -maxdepth 1 -type f \
    \( -name '*conftest*.gcno' -o -name '*conftest*.gcda' \) -delete
make -j "$jobs" erasure_code/ring_test
test_status=0
make check TESTS=erasure_code/ring_test > "$report/tests.log" 2>&1 || test_status=$?
cat "$report/tests.log"
if [[ -f test-suite.log ]]; then
    cp test-suite.log "$report/test-suite.log"
    cat test-suite.log
fi
if [[ -f erasure_code/ring_test.log ]]; then
    cp erasure_code/ring_test.log "$report/ring_test.log"
fi
if [[ -f erasure_code/ring_test.trs ]]; then
    cp erasure_code/ring_test.trs "$report/ring_test.trs"
fi

# Preserve unexecuted instrumented files in the denominator. Assembly cannot be
# measured by GCC gcov, and test-program lines do not belong to library coverage.
# CLI filters are relative to the invocation directory, not --root. Run from
# the source snapshot and search the out-of-tree build directory explicitly.
cd "$scratch/source"
coverage_status=0
"$scratch/venv/bin/gcovr" --root "$scratch/source" \
    --object-directory "$scratch/build" --gcov-executable "${GCOV:-gcov}" \
    --filter 'erasure_code/aarch64/ring_(4_2|8_3|10_1)\.c$' \
    --html-details "$report/index.html" \
    --xml-pretty --xml "$report/coverage.xml" \
    --json-summary "$report/summary.json" \
    --txt "$report/lines.txt" --print-summary "$scratch/build" || coverage_status=$?
if [[ $coverage_status == 0 ]]; then
    python3 - "$report/summary.json" <<'PY' || coverage_status=$?
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    summary = json.load(stream)
files = {item["filename"]: item for item in summary["files"]}
failed = False
for ratio in ("4_2", "8_3", "10_1"):
    name = f"erasure_code/aarch64/ring_{ratio}.c"
    item = files.get(name)
    if not item or not item["line_total"]:
        print(f"ERROR: Missing line coverage for {name}", file=sys.stderr)
        failed = True
        continue
    covered, total = item["line_covered"], item["line_total"]
    print(f"{name}: {covered}/{total} lines ({100 * covered / total:.2f}%)")
    if covered * 100 <= total * 80:
        print(f"ERROR: {name} must exceed 80% line coverage", file=sys.stderr)
        failed = True
sys.exit(int(failed))
PY
fi
if [[ $coverage_status == 0 ]]; then
    echo "Ring=$ring coverage report: $report/index.html"
else
    echo "Coverage report generation failed (status=$coverage_status)." >&2
fi
if [[ $test_status != 0 ]]; then
    echo "Ring unit tests failed; see $report/ring_test.log and $report/test-suite.log" >&2
    exit "$test_status"
fi
exit "$coverage_status"
