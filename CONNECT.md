# Ashen · Connect

[Agent workflow](AGENTS.md) · [Models](MODELS.md) · [Shot reference](STUDIO.md)

Take a whole scene to another program, change it there and bring it home. Bring in a world somebody made elsewhere. Work in both programs at once. Teach Ashen a kind of file it has never seen. Ashen needs none of the other programs to do its own work.

## There and back

```bash
./run.sh agent export metropolis
./run.sh agent bring takes/exports/metropolis.glb
```

Use the path the export answers with. A scene leaves with its shapes, materials and pictures, sun, lamps and sky, cameras with their flights, zooms and cuts, groups, and everything that moves, people and crowds included. Open the file elsewhere, change what you like, save it as `.glb` or USD and pass that file to `bring`.

Only what somebody changed comes back. `changed` says it in words, such as `crate moved, turned`. All else stays the scene it was, with its people, cities, tracks and effects still made by Ashen. A thing whose shape or pictures were changed comes back as a [model](MODELS.md) in its place. The answer has the new scene in `file` and `scene`, and a picture of it in `look`. Compare that with the other program before you go on.

- `left_behind` says what could not go along, and `notes` what could not come back. Read both.
- Keep the custom properties when you save elsewhere, called extras in glTF. Ashen knows its things by them, and by their names where they are lost. In Blender’s glTF export tick Include > Custom Properties, Cameras and Punctual Lights.
- `--sound TAKE` sends sound along as a `.wav` beside the file. The sky goes beside it as an `.hdr`.
- A Python shot leaves with `./run.sh agent export takes/idea.py`, with everything it draws, its cuts and its light. It goes one way, as its calls are a program. For changes both ways use a JSON scene.
- A scene from elsewhere takes the same way. A file with cameras, lamps or many things becomes a scene of its own. `--kind scene` asks for that, and `--kind model` makes one thing of it.

## Kinds of files

| File | In | Out | What it holds |
| --- | --- | --- | --- |
| `.glb`, `.gltf` | yes | `.glb` | The most. Start here for Blender, Godot, Unity, Unreal and the web. |
| `.usd`, `.usda`, `.usdc`, `.usdz` | yes | `.usdz` | Whole scenes with cameras and lamps, for iPhone, Quick Look, Houdini, Maya, Omniverse and Unreal. One clip. |
| `.fbx` | yes | with Blender | Things, clips, bones, cameras and lamps. Its lamps have no unit, so compare their strength. |
| `.obj`, `.stl`, `.ply` | yes | teach it | Shapes and simple materials |
| `.blend` | with Blender | with Blender | Everything Blender can pass on |
| `.abc` | with Blender | with Blender | Shapes, cameras and movement, no materials |
| `.dae`, `.bvh`, `.x3d`, `.svg`, `.3mf` | with Blender, where that version opens them | teach it | |
| Any other | teach it | teach it | What you teach |

Where the table says Blender, Ashen starts the one on this computer by itself, out of sight. Set `BLENDER` to the path of another. Without Blender, save the file as `.glb` where it came from.

Whole scenes were taken there and back through Blender 5.2 and Godot 4.6. The other programs named here read these files too, but were not tried.

## A kind of file Ashen does not know

Run `bring` or `export` as always, with `--format` for a new kind to write. The answer names a small Python file in `takes/ways/`, already begun, and shows how the file starts. Fill in `read`, `write` or both, then run the same command again. From then on Ashen knows that kind.

1. Find out how the file is built. Read its description or look at its first bytes.
2. Fill the `stage`, the one open description of a world that every kind goes through. The file you fill in explains it.
3. Look at the picture in the answer beside one from the program the file came from. Fix the file until both match.

Such a file is a program. Ashen runs it when you ask for it from the shell. Over MCP and `agent call` it runs only as it already ran there. Read one from somebody else before you use it.

## Both programs at once

```bash
./run.sh agent link SCENE
./run.sh agent link NAME --live
```

The first makes a folder, `takes/links/NAME`, and says how to open it on the other side. The second keeps both in step until you stop it. Leave it running in the background. Things you move, turn, resize, tint, add or take away on one side change on the other, lamps and cameras too, and Ashen’s picture of the scene shows in the other program.

| Program | How |
| --- | --- |
| Blender 4.2 or later | Edit > Preferences > Add-ons > Install from Disk, choose [connect/blender/ashen.py](connect/blender/ashen.py). Open the sidebar of the 3D view with N, choose Ashen, link the folder. The world opens in a scene of its own called Ashen, and your other scenes stay as they are. |
| Godot 4 | Copy [connect/godot/ashen.gd](connect/godot/ashen.gd) into the project, put it on an empty Node3D and set Folder. It works in the editor and in a running game. Turn Things off if a game makes and removes things all the time. |
| Any other | It takes part by reading and writing small files in that folder. [link.py](mac/studio/link.py) begins with all there is to know. A program that can only save whole files can write `world-1.glb`, `world-2.glb` and so on. |

- Change the scene from here with `./run.sh agent link NAME --set '{"objects":{"crate":{"position":[1,0,0]}}}'`. It takes effect at once on every side.
- `--wait 60` answers as soon as somebody changes something, with what it was. Stop the `--live` command to end the link.
- Any number of programs can share one link. When two change the same place of the same thing, the last one counts. What one takes away stays away.
- If Ashen cannot take a change, it says why in the other program and in its answer. Nothing there is lost. Put it right, and it goes over.
- The scene as it stands is always in `takes/links/NAME/scene.json`. Render that.

## What stays in Ashen

Light inside skin, the shine of hair, your own Metal shaders, sparks, smoke, dust, fog and weather, reflections and global light as Ashen draws them. Water, cloth and other fine motion leaves as some of its moments, each melting into the next. Other programs light the same things in their own way, so their picture is close and not the same. On Linux, surfaces Ashen draws by rule, such as bricks, bark and windows, leave in plain colors. On a Mac they leave as pictures.
