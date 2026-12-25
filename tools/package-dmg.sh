#!/bin/bash
# Wrap a trusted, checksummed Studio release without local build products.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: bash tools/package-dmg.sh RELEASE.zip SHA256 OUTPUT.dmg" >&2
    exit 2
fi
disk_files="$(cd "$(dirname "$0")/dmg" && pwd -P)"
archive=$1
output=$3
if [[ $output != *.dmg || -e "$output" || -L "$output" ]]; then
    echo 'Choose a new .dmg path.' >&2
    exit 1
fi
if [[ "$(shasum -a 256 < "$archive" | cut -d ' ' -f1)" != "$2" ]]; then
    echo 'The ZIP does not match the release checksum.' >&2
    exit 1
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/ashen-volume.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
stage="$work/Studio"
mkdir "$stage"
unzip -q "$archive" -d "$stage"
[[ -x "$stage/ashen-engine/run.sh" && -f "$stage/ashen-engine/AGENTS.md" ]]
install -m 755 "$disk_files/Install Ashen.command" "$stage/"
install -m 644 "$disk_files/Start Here.html" "$stage/"
volume='Ashen Studio Director'
if diskutil image create from -help >/dev/null 2>&1; then
    diskutil image create from --format UDZO --volumeName "$volume" "$stage" "$output" >&2
else
    hdiutil create -srcfolder "$stage" -volname "$volume" -format UDZO "$output" >&2
fi
shasum -a 256 "$output"
