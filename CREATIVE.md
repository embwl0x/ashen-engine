# First cuts with Ashen

Run these commands at the engine root on Mac. Start with [the six-second example](examples/floating_garden.py). It uses the built-in surface sounds and needs no external assets. Only run Python shots you trust.

## Build the difficult moments first

```sh
./run.sh shot examples/floating_garden.py inspect --boundaries
./run.sh shot examples/floating_garden.py preview --at 1.35,2.1,3.416667,5.9 --fps 60
./run.sh shot examples/floating_garden.py render --size 960x540 --fps 60 --quality film --lighting raster --subframes 2 --samples 1 --bloom .11 --timings
```

Use the returned `file` for MOVIE below. Every render has a fresh take directory. Keep the source, receipt and event list with the movie when moving it elsewhere.

- `studio.cinematic.follow` aims ahead on a path in metres and seconds. Put `jewel` at its returned centre. `arrival` moves a part into alignment, drops it onto its seat and holds it there.
- `garden` keeps stone, ground cover, trees and water in the same moving coordinate system. Give each garden a stable name and seed. Use `detail="near"` for hero pieces and `detail="far"` for distant spray. Keep detail fixed per garden to avoid popping. Each flowing near waterfall uses one of 16 volume slots shared with other effects. A far waterfall uses no slots.
- In the module defining `build`, declare `BOUNDARIES = {"wings": [1.202, 4.608]}` for exact entrances, exits or other risky times in seconds. Inspection builds the scene at those times and every event, up to 256 distinct times. It reports the peak volume count or the first failing time and declared names. It samples only those instants, without shading or rendering the rest of the shot.

## Give sound and motion one clock

```python
from studio.events import Timeline
EVENTS = Timeline(60, [
    dict(name="keystone", frame=81, material="stone", strength=.9, position=[0, 4, 1]),
])
SOUNDTRACK = {"cues": EVENTS.cues()}
landing = EVENTS.time("keystone")
```

Use `landing` as the contact time in `arrival`, lights and camera reactions. Frame zero is the start. Changing preview fps preserves authored seconds. Give each of up to 128 contacts a unique name. Strength zero mutes a contact. Position is world XYZ, and optional pan is explicit from −1 to 1. Cues use Ashen's existing surface sounds. Keep score, ambience and effects separately if you need to remix them.

Rendering writes a matching `MOVIE.events.json` beside the movie, replacing its extension. Rescoring retains the picture timeline unless a Python score supplies a new one. For an external mix, give review a JSON file in the same form as `EVENTS.as_dict()`.

## Review only what needs attention

```sh
./run.sh agent watch MOVIE
./run.sh agent review MOVIE --span 1 2.7
./run.sh agent review MOVIE --reference EARLIER --at 1.35,2.1 --crop 320 110 320 320
./run.sh agent review MOVIE --events contacts.json --stem effects.wav
```

Open `look` first. The JSON names the sheets, native pixel PNG crops, report and optional clip. Crop arguments are left, top, width and height in source pixels. Reference crops require equal picture dimensions. Mean RGB difference measures change in small views. Judge artistic quality by looking and listening.

- Supply 1–12 times with `--at`. Without times, review samples before, at and after up to four contacts, prioritising uncertain ones in the requested span. Otherwise it samples up to six evenly spaced moments.
- `--span START DURATION` makes an excerpt up to 12 seconds long, scaled to fit 1280 pixels, with the current mix when present. It re-encodes at the nearest whole fps up to 120. Event analysis covers the whole declared list, even when the excerpt is short.
- `event_sync` looks for distinct attacks within one authored frame. A nearby attack might be music. Weak or competing attacks require listening. Supply a time-aligned effects stem of equal duration to help identify masking. No timeline means unassessed. Ordinary `watch` checks for a sidecar on the local CLI. Use `watch MOVIE --near 1.35` for nine adjacent frames.
- Data-only `agent call` and MCP review accept completed shot or score IDs for movie and reference. Local paths, external timelines, stems and approval files use the CLI.

## Preserve an approved take

These local commands require FFmpeg and ffprobe. Store the approval JSON returned in `file` as RECORD. Use matching source and receipt files from each version.

```sh
./run.sh agent approve EARLIER --shot old.py --lock path,EVENTS,GARDENS --receipt old-receipt.json
./run.sh agent check MOVIE --against RECORD --shot new.py --receipt new-receipt.json
./run.sh agent review MOVIE --reference EARLIER --against RECORD --shot new.py --receipt new-receipt.json
./run.sh agent carry NEW_PICTURE --reference EARLIER
```

Read `match`, `changed` and `missing`. The record compares picture timing, AAC packets and optional picture settings and source definitions. A lock fingerprints named top-level declarations directly. Include their dependencies explicitly, or omit `--lock` to compare the whole Python syntax tree. Imported files and visual equivalence need separate review.

Carry copies the new picture and the earlier AAC into a fresh MP4. Both movies need constant frame rate, the same frame count and timing, and zero start. The approved track must match picture duration within one sample. Carry verifies the encoded AAC packets, configuration and timing after copying. It cannot tell whether a changed gesture still belongs on a beat.

## Find expensive intervals

Opt into `--timings` on a Mac Metal shot render or agent render. The response gives the slowest interval. Open `timings.intervals` in the receipt for ordered frame delivery, scene and geometry preparation, placement counts, submission, pixel collection and GPU busy time. Intervals split at cuts and widen for long shots. Frame numbering starts at zero. Startup affects the first interval.

Worker times overlap each other and GPU work. GPU busy seconds count overlapping queues once and can include work on later frames. They do not give individual core occupancy. Geometry includes uploads inside placement. Writer tail includes shutdown. Encoder-only time is unavailable. Sound is outside these intervals.
