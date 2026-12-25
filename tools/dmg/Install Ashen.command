#!/bin/bash
# Install a Studio workspace, finish one that was interrupted or bring an older one up to date.
set -euo pipefail
source_dir="$(cd "$(dirname "$0")" && pwd -P)/ashen-engine"
dest="$HOME/Applications/Ashen Studio Director"
show=1
if [[ $# == 2 && $1 == --destination && $2 == /* && $2 != / ]]; then
    dest="$2"
    show=0
elif [[ $# != 0 ]]; then
    echo 'Usage: Install Ashen.command [--destination /absolute/path/to/folder]' >&2
    exit 2
fi

echo "Ashen  /  Studio Director"
echo "Installing to $dest"
echo 'The first setup downloads a private Python environment and builds the Metal renderer.'
export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"

if [[ -L "$dest" ]] || [[ -e "$dest" && ! ( -f "$dest/run.sh" && -d "$dest/mac/studio" ) ]]; then
    echo 'This folder already exists and Ashen is not in it. Your files are unchanged.'
    echo 'Choose another destination. See Start Here.html.'
    exit 1
fi
if [[ -e "$dest/.git" ]]; then
    echo 'This folder is a Git checkout. Bring it up to date with git pull.'
    exit 1
fi
if [[ "$(uname -sm)" != 'Darwin arm64' ]]; then
    echo 'Use a native Apple Silicon Mac terminal with Rosetta disabled.'
    exit 1
fi
if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --find clang++ >/dev/null 2>&1; then
    echo 'Install the Apple Command Line Tools with xcode-select --install and try again.'
    exit 1
fi
if ! command -v uv >/dev/null; then
    echo 'Install uv first. With Homebrew, run brew install uv. See Start Here.html for other options.'
    exit 1
fi
if [[ ! -x "$source_dir/run.sh" || ! -f "$source_dir/mac-arm64.lock" ]]; then
    echo 'Run this installer next to its original ashen-engine folder on the disk image.'
    exit 1
fi

stopped() {
    rm -rf "$dest.installing"
    echo 'The engine was not copied completely. Fix what it says above, then open Install Ashen again.'
}
trap stopped EXIT
if [[ -e "$dest" ]]; then
    # Takes and your own files stay. A file of the engine that is different now is kept in "earlier engine".
    echo 'Ashen is here already. Bringing it up to date…'
    kept="earlier engine/$(date '+%Y-%m-%d %H.%M.%S')"
    cd "$source_dir"
    find . -type f -print0 | while IFS= read -r -d '' file; do
        if cmp -s "$file" "$dest/$file"; then continue; fi
        if [[ -e "$dest/$file" ]]; then
            mkdir -p "$dest/$kept/$(dirname "$file")"
            cp -p "$dest/$file" "$dest/$kept/$file"
        fi
        mkdir -p "$(dirname "$dest/$file")"
        cp -p "$file" "$dest/$file.new"
        mv -f "$dest/$file.new" "$dest/$file"
    done
    if [[ -d "$dest/$kept" ]]; then echo "The files that were replaced are in $dest/$kept"; fi
else
    # A copy that is cut off never stands at the destination.
    mkdir -p "$(dirname "$dest")"
    rm -rf "$dest.installing"
    ditto "$source_dir" "$dest.installing"
    mv "$dest.installing" "$dest"
fi
trap - EXIT
cd "$dest"
./run.sh setup
echo 'Rendering your first Metal preview…'
preview=$(./run.sh agent preview start) || { printf '%s\n' "$preview"; exit 1; }
printf '%s\n' "$preview"
image=$(printf '%s' "$preview" | .venv-metal/bin/python -I -B -c '
import json, sys
from pathlib import Path
result = json.load(sys.stdin)
image = Path(result["file"])
receipt = json.loads(Path(result["receipt"]).read_text())
if not image.is_file() or receipt["device"]["backend"] != "Metal":
    raise SystemExit("Could not confirm a Metal preview. See ONBOARDING.md.")
print(image.resolve())
')
printf '\nReady. Give your agent this folder and your idea.\n%s\n' "$PWD"
if [[ $show == 1 ]]; then
    open "$image" || printf 'Open %s to see your preview.\n' "$image"
fi
