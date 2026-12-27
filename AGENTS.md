# Ashen on Apple Silicon

Work from the root of [Ashen](https://github.com/embwl0x/ashen-engine). [Setup](ONBOARDING.md) · [Feature index](FEATURES.md) · [Reference](STUDIO.md) · [Troubleshooting](MAC.md#troubleshooting)

## First picture

For a new brief on a ready checkout, choose the missing details. Ask only if a decision blocks the shot.

1. Run `./run.sh agent describe object bottle` with the shape you want. It gives size, defaults and two small shots framed for it. Ask for several together with `./run.sh agent describe bottle,s.floor,s.light`. Try `describe s` for all calls, `describe camera.focus` for a field or `describe "how do I make letters glow"`.
2. Adapt the returned `json` into `takes/idea.json` or `python` into `takes/idea.py`. Metres, Z up, front toward −Y, angles in degrees. Time `t` is seconds, `s.u` goes from 0 to 1. Review Python before running it, including dry runs.
3. Draw and open the returned `file`. For a first look at a built-in, try `./run.sh agent preview start --size draft`.

| | JSON or built-in name | Trusted Python |
| --- | --- | --- |
| Still | `./run.sh agent preview takes/idea.json --size draft` | `./run.sh shot takes/idea.py preview --size draft` |
| Six moments | `./run.sh agent board takes/idea.json` | `./run.sh shot takes/idea.py board` |
| Movie | `./run.sh agent render takes/idea.json` | `./run.sh shot takes/idea.py render` |

Choose preview times within the shot, such as `--at 0,1,2` for two seconds. Look at the board before export. Repeat quality and fps on each draw. Film is the default even at draft size. Movie defaults to 1080p60 H.264 MP4. Add `--dry-run` to plan and check `plan.scene_samples` before a long render.

## Other requests

- **Revision** — start from the previous take’s `scene.json` or revision ID, or the working Python script and assets. Recover settings from `receipt.json`. Edit the track when it overrides the field. Save separately and keep the original.
- **Setup** — reuse the current install. The Mac app gives the path, usually `~/Ashen`. For a new download use the [Mac engine ZIP](ONBOARDING.md#2-get-the-engine) unless the original Bridge assets or full repository are needed. Follow [setup](ONBOARDING.md) through step 3. Verify one preview and its Metal receipt, reusing the installer preview when available. Show the still, checkout path, GPU and limits. Without a brief, stop and ask “What would you like to see?”
- **Other platforms** — [Linux](LINUX.md) uses the same commands with `--quality film` or `high`, even without a GPU. See [Windows](WINDOWS.md). If unable to render, supply source and a launch command.
- **Engine improvements** — use the relevant open item or limit in [QUALITY.md](QUALITY.md). All work goes through one core, [`mac/studio/crew.py`](mac/studio/crew.py). Write what is done to one item as a plain function and hand the list to `each`, or to `every` when the results are wanted again. Every free core then takes from it, also inside a single job. Never start processes or threads of your own for speed and never name a number of cores. `linux/tests/test_one_core.py` fails if you do. Record render evidence and limits. Keep useful example sources. Clean up only disposable reviews you created. Keep the original `Ashen Core/` and `Ashen Bridge/` kits intact.

## Choose a route

Prefix commands with `./run.sh`. For bring, sculpt and film, open `look`, follow `do` and run `next` until `ready` is true.

| Need | Start here |
| --- | --- |
| Picture, several sides of a figure or a model | `agent bring PICTURE`, `agent bring FOLDER` or `agent bring FILE.glb` · [Pictures](PICTURES.md) · [Models and export](MODELS.md) |
| Person, creature or prop from scratch | `agent sculpt NAME --start traveler` · [Sculpting and likeness](SCULPTING.md) |
| A street, shop or town | `agent describe town harbour` · [Towns](STUDIO.md#draw-a-house-or-a-town) · [Crowds](CHARACTERS.md#crowds) |
| Hills, lakes, woods, plants, daylight or weather | `agent describe s.land,s.plant,s.world` · [Land](STUDIO.md#land) · [Plants](STUDIO.md#plants-and-cover) · [World](STUDIO.md#world) · [Weather](STUDIO.md#fire-water-and-weather) |
| A person who acts or an animal that moves | `agent describe verb drink` · [Deeds](CHARACTERS.md#deeds) · [Animals](CHARACTERS.md#other-joints) |
| Walk, gesture, hold or speak | `agent inspect pickup --at 1.45` · [Characters](CHARACTERS.md) · [Movement](MOVEMENT.md) · [Performance](PERFORMANCE.md). Check silhouette, soles, contacts and grasp. |
| Cuts, camera flights, focus, glass or lighting | [Directing](DIRECTING.md) · [Optics](OPTICS.md) · [Lamps](STUDIO.md#lamps) · [Geometry](STUDIO.md#automatic-geometry) |
| Copies, wind, water, falling props or things that break | [Copies](STUDIO.md#copies-and-groups) · [Swarms and cloth](STUDIO.md#swarms-and-cloth) · [Dynamics](DYNAMICS.md) |
| A surface from a name or a photo | `agent describe made granite` · [Materials](STUDIO.md#what-things-are-made-of) |
| Letters, signs or screens | [Text and pictures](STUDIO.md#letters-and-pictures) · [Titles](FILMS.md#titles) |
| Meshes or shaders | [Python shots](STUDIO.md#python-shots) · [Custom Metal](STUDIO.md#custom-metal) · [Astra](ASTRA.md) |
| Several shots | `agent film NAME`, edit `film.json`, finish with `--final` · [Films](FILMS.md) |
| Sound | Add `--soundtrack auto`, `--cue 2:reveal`, `--footsteps`, `--impacts` or `--mix @FILE` on render. For an existing movie use `agent score MOVIE` · [Sound](SOUND.md) |
| Viewer on Mac | `app` shows work in progress. Use `show PICTURE "what it is"` for other pictures, and `show PATH` to pull up a film, a take, a scene or a folder when the user wants to see it there. Run `agent listen` in the background while you work and after. It ends when the user points at a spot and says something. `person_watching` has their words, `on` what they pointed at, `change` or `only_this` where it is written. Do that first, then listen again. `agent point TAKE X Y` asks about any spot. |
| Data only | Pipe [one request](STUDIO.md#one-json-request) to `agent call` or use [MCP](STUDIO.md#connecting-an-mcp-client) with `agent serve`. Use `ashen_guide` with `ask` for the same answers. |

Run `./run.sh agent capabilities` for device and sound support. If an example is missing use `./run.sh update`. Offer it when a reply includes `update`.

## Check and deliver

Check exit status or MCP `isError`. Read [errors](STUDIO.md#when-something-fails) at `path`, or Python `file` and `line`. Run `./run.sh agent watch MOVIE`, open its sheet and check `found`. [Verify the take](STUDIO.md#verify-a-take). Deliver the returned `file`, editable source, duration, output and internal sizes, frame rate and audio status. Report render time separately. Claim only renders you have. Keep takes local unless asked to share them.
