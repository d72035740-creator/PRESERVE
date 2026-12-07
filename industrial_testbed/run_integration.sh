#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 /path/to/pinned-depth-anything-v2-small.onnx /path/to/new-run-folder" >&2
    exit 2
fi

checkpoint=$(realpath -e "$1")
mkdir -- "$2"
destination=$(realpath -e "$2")
cd -- "$(dirname -- "$0")/.."
python_exec=${PRESERVE_PYTHON:-python}
: "${XDG_CACHE_HOME:=$destination/cache}"
export XDG_CACHE_HOME
if ! "${BLENDER:-blender}" --background --threads 2 --python-exit-code 1 \
    --python industrial_testbed/scripts/render_sensor_survey.py -- \
    --output "$destination/observations" > "$destination/blender.log" 2>&1; then
    tail -n 40 "$destination/blender.log" >&2
    exit 1
fi
"$python_exec" -m examples.industrial_integration \
    --survey "$destination/observations" --checkpoint "$checkpoint" \
    --output "$destination/evidence"
"$python_exec" -m benchmarks.grand_challenge.verify_industrial \
    "$destination/evidence/industrial-report.json" "$destination/evidence/independent-audit.json"
