#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tools/include
cd .tools/include
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
header() {
    if [[ -f "$1" ]]; then
        echo "$3  $1" | sha256sum -c -
        return
    fi
    curl -fsSL --retry 3 "$2" -o "$tmp"
    echo "$3  $tmp" | sha256sum -c -
    install -m 644 "$tmp" "$1"
}
header 'json.hpp' 'https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp' 'AAF127C04CB31C406E5B04A63F1AE89369FCCDE6D8FA7CDDA1ED4F32DFC5DE63'
header 'httplib.h' 'https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.70.0/httplib.h' 'AFEEDAF2711C84793BFD09C9A20ABF1B67747163F9B0BE72F860E93DE8DDBA55'
