#!/bin/bash
set -eo pipefail
destination=${1:?Usage: ./sync.sh <name>@<address>:<root> [rsync options]}
cd "$(dirname "$0")"
{ git ls-files -z --cached --others --exclude-standard; printf 'media/uvg\0'; } \
    | rsync -ahr --info=name,progress2 --ignore-missing-args --from0 --files-from=- "${@:2}" ./ "${destination}/"
