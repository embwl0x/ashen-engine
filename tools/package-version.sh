# Sourced by the package scripts, with the README that goes in as its argument. Every package says which version it is and
# lists what it holds, so that ./run.sh update and the Mac app know what is Ashen's and what somebody added or changed.
version="$(TZ=UTC0 git log -1 --format=%cd --date=format-local:%Y.%m.%d.%H%M)-$(git rev-parse --short=9 HEAD)"
own=$(mktemp -d "${TMPDIR:-/tmp}/ashen-own.XXXXXXXX")
trap 'rm -rf "$own"' EXIT
printf '%s\n' "$version" > "$own/.ashen-app"
mkdir "$own/all"
git archive --format=tar HEAD -- "${paths[@]}" | tar -x -C "$own/all"
cp "$1" "$own/all/README.md"
sum=(shasum -a 256); ! command -v sha256sum >/dev/null || sum=(sha256sum)
(cd "$own/all" && find * -type f -print0 | LC_ALL=C sort -z | xargs -0 "${sum[@]}") > "$own/.ashen-files"
