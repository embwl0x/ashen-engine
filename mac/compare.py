"""Compare two completed Metal takes of the same Bridge shot, side by side.

Adapted from Ashen Bridge rc6 compare.py, copyright 2026 Nick, Apache-2.0.
Uses Mac resource checks, native playback and 30, 60 or 120 fps frame plans.
"""
import argparse
import hashlib
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

from PIL import Image
from frame_rates import BRIDGE_FPS

ROOT = Path(__file__).resolve().parents[1]
TAKES = ROOT / "takes"
PACK = ROOT / "Ashen Bridge" / "Bridge"
PINS = "64688521e57bd5c8f12ecb09271fd4b161fce00da54bcb3c04c8d8032dff3097"


def plain(path):
    return path.is_file() and path.resolve() == path and path.stat().st_nlink == 1


def take_path(name):
    path = Path(name)
    if path.parent == Path("."):
        path = TAKES / path
    path = path.absolute()
    if path.parent != TAKES or path.resolve() != path or not path.is_dir():
        raise ValueError(f"Choose an existing, unlinked take under {TAKES}.")
    return path


def frame_plan(mode, fps):
    if mode in ("still", "preview"):
        if fps != 6:
            raise ValueError("Bridge drafts use 6 fps.")
        return [143] if mode == "still" else list(range(0, 240, 5))
    if fps not in BRIDGE_FPS:
        raise ValueError("Unexpected frame rate.")
    n = fps // 30
    return {
        "photo": [143*n],
        "gate": [0, 143*n, 240*n-1],
        "crossing": list(range(122*n, 182*n)),
        "full": list(range(240*n)),
    }[mode]


def read(folder, pins):
    if os.path.lexists(folder / "Incomplete.html") or not all(
            plain(folder / file) for file in ("receipt.json", "settings.json")):
        raise ValueError(f"Missing receipt or incomplete take in {folder}.")
    receipt = json.loads((folder / "receipt.json").read_bytes())
    settings = json.loads((folder / "settings.json").read_bytes())
    resources = {"Bridge.metal"} | {key.removeprefix("reach/") for key in pins["files"]
                                    if key.startswith("reach/") and key.endswith((".png", ".tif"))}
    if (receipt["backend"] != "Metal" or receipt["denied"] != []
            or receipt["scene"]["settings"] != settings or receipt["kit"] != pins["kit"]
            or receipt["pins_sha256"] != PINS or not receipt["device"]
            or sorted(receipt["resources"]) != sorted(resources)):
        raise ValueError(f"Unverified Metal render or mismatched settings in {folder}.")
    indices = frame_plan(receipt["mode"], receipt["fps"])
    rows = receipt["frames"]
    names = [f"F{i:03}.png" for i in indices]
    draft = receipt["mode"] in ("preview", "still")
    size = (640, 360) if draft else (1920, 1080)
    if len(rows) != len(names) or set(folder.glob("F*.png")) != {folder / n for n in names}:
        raise ValueError(f"Incomplete or unexpected pictures in {folder}.")
    for row, index, name in zip(rows, indices, names):
        path = folder / name
        if (row["frame"] != index or row["png"] != name or not plain(path)
                or len(row["samples"]) != (1 if draft else 8)):
            raise ValueError(f"Check {path} against its receipt.")
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != size:
                raise ValueError(f"Unexpected dimensions or format in {path}.")
            image.verify()
    return receipt, indices


def movie(folder, fps):
    for path in [folder / f"Bridge-{fps}fps.mp4", *sorted(folder.glob("Film-*.webm"))]:
        if plain(path):
            return quote(path.relative_to(TAKES).as_posix())
    return ""


def page(folders, receipts, indices):
    from watch import header
    fps = receipts[0]["fps"]
    count = len(indices)
    films = [movie(folder, fps) for folder in folders]
    result = [header("Through the arch", "BRIDGE · METAL"),
              f'<article><p>{count} frames · {fps} fps · Select an image to inspect its PNG.</p>',
              '<div class="sides" style="--n:2;gap:10px">']
    for folder, film in zip(folders, films):
        url = quote(folder.name)
        picture = f"{url}/F{indices[0]:03}.png"
        result.append(f'<figure><a href="{picture}" target="_blank" rel="noopener">'
                      f'<img alt="{escape(folder.name)}" src="{picture}"></a>')
        if all(films):
            result.append(f'<video muted playsinline hidden preload="metadata" src="{film}"></video>')
        result.append(f'<figcaption>{escape(folder.name)} · <a href="{url}/settings.json">Settings</a>'
                      f' · <a href="{url}/receipt.json">Receipt</a></figcaption></figure>')
    result.append('</div><div class="bar">')
    if count > 1:
        result.append('<button id="play">Play</button><button id="previous">Previous</button>'
                      '<button id="next">Next</button>'
                      f'<input id="rail" aria-label="Frame" type="range" min="0" max="{count-1}" value="0">'
                      '<output></output>')
        result.append(f'</div><script>const frames={json.dumps(indices)},fps={fps};' + CONTROLS + '</script>')
    else:
        result.append('</div>')
    return "".join(result) + "</article></body></html>"


CONTROLS = """
const byId = id => document.getElementById(id);
const rail = byId('rail'), play = byId('play'), videos = [...document.querySelectorAll('video')];
const links = [...document.querySelectorAll('figure > a')];
let i = 0, timer, serial = 0, playing = false, useMovies = videos.length === 2;
function mark(value) {
  i = Math.max(0, Math.min(frames.length-1, value));
  rail.value = i;
  document.querySelector('output').textContent = 'F'+String(frames[i]).padStart(3,'0');
}
function pause() {
  serial++; playing = false; clearTimeout(timer);
  videos.forEach(v => {v.pause(); v.hidden = true});
  links.forEach(a => a.hidden = false);
  play.textContent = 'Play';
}
async function inspect(value) {
  const token = ++serial;
  mark(value);
  const file = 'F'+String(frames[i]).padStart(3,'0')+'.png';
  const pics = links.map(a => {
    const img = new Image(); img.src = new URL(file, a.href); img.alt = a.firstElementChild.alt;
    return img;
  });
  try {await Promise.all(pics.map(img => img.decode()))}
  catch {if(token===serial){pause();document.querySelector('output').textContent='Missing frame'} return}
  if (token !== serial) return;
  links.forEach((a,j) => {a.href = pics[j].src; a.replaceChildren(pics[j])});
  if (playing) {
    if (i === frames.length-1) pause();
    else timer = setTimeout(() => inspect(i+1), 1000/fps);
  }
}
function jump(value) {pause(); inspect(value)}
function follow(token) {
  if (token !== serial) return;
  const [a,b] = videos;
  if (a.ended || b.ended) return jump(frames.length-1);
  if (Math.abs(a.currentTime-b.currentTime) > .06 && !b.seeking) b.currentTime = a.currentTime;
  mark(Math.floor(a.currentTime*fps));
  requestAnimationFrame(() => follow(token));
}
play.onclick = async () => {
  if (playing) return jump(i);
  if (i === frames.length-1) mark(0);
  playing = true; play.textContent = 'Pause';
  if (!useMovies) return inspect(i);
  const token = ++serial;
  links.forEach(a => a.hidden = true);
  try {
    await Promise.all(videos.map(v => {v.hidden = false; v.currentTime = i/fps; return v.play()}));
    follow(token);
  } catch {if (token === serial) {useMovies = false; jump(i)}}
};
rail.oninput = () => jump(+rail.value);
byId('previous').onclick = () => jump(i-1);
byId('next').onclick = () => jump(i+1);
mark(0);
"""


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--output", default="Compare.html", help="New HTML filename under takes/")
    args = parser.parse_args(argv)
    try:
        dest = TAKES / args.output
        if dest.parent != TAKES or dest.suffix.lower() != ".html" or os.path.lexists(dest):
            raise ValueError("Choose an unused filename such as --output second.html.")
        pins_path = PACK / "pins.json"
        if not plain(pins_path) or hashlib.sha256(pins_path.read_bytes()).hexdigest() != PINS:
            raise ValueError("The original Bridge pins changed.")
        pins = json.loads(pins_path.read_bytes())
        watch = PACK / "watch.py"
        if not plain(watch) or hashlib.sha256(watch.read_bytes()).hexdigest() != pins["files"]["watch.py"]:
            raise ValueError("The original Bridge player changed.")
        folders = [take_path(name) for name in (args.old, args.new)]
        (a, left), (b, right) = [read(f, pins) for f in folders]
        if left != right or a["fps"] != b["fps"] or a["mode"] != b["mode"]:
            raise ValueError("Choose the same mode and frame rate for both takes.")
        html = page(folders, [a, b], left)
        with dest.open("x", encoding="utf-8") as out:
            out.write(html)
        print(dest)
    except (ValueError, TypeError, OSError, KeyError, SyntaxError) as exc:
        parser.exit(1, f"Unable to compare these takes. {exc}\n")
