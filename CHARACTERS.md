# Direct a character

Ashen generates a clothed adult figure, a joint pose and Metal surface detail on the Mac. It needs no character files, motion clips, texture downloads or additional packages. This first version makes **stylized characters**. The most useful controls for a performance are where the eyes lead, when the head follows and where the weight shifts.

[Walking scene](examples/person.json) · [Close-up](examples/afterglow.py) · [Tracking shot](examples/crossing.py) · [Export settings](STUDIO.md#output)

## Start with a shot

Run from the checkout root after [setup](ONBOARDING.md).

```sh
./run.sh agent board person
./run.sh agent inspect person --at 0.15
./run.sh agent preview person --at 1 --size hd --patch '{"objects":{"hero":{"person":{"style":0.65,"hair":"#471820","smile":0.7}}}}'
```

Keep the preview's revision ID. Pass it in place of `person` for the next edit, board or film. `inspect` returns world coordinates under `framing.hero.joints` and the gait's left and right stance flags under `framing.hero.contacts`. The preview receipt also contains these values. Look at the soles in the image to confirm contact with the set.

For [MCP](STUDIO.md#connecting-an-mcp-client), call `ashen_preview` with

```json
{"scene":"person","at":1,"size":"hd","patch":{"objects":{"hero":{"person":{"smile":0.7}}}}}
```

Use `ashen_read` to recover the editable scene, `ashen_schema` for the fields and `ashen_inspect` for pose data. The same 11 tools handle characters and ordinary scenes.

### Frame a portrait

```sh
./run.sh agent frame person --subject hero.head --at 1.15 --fill .82
```

Pass the returned ID to `./run.sh agent preview ID --at 1.15 --size hd`. Use `hero.chest` for a medium shot or `hero` for the entire body. Substitute the actual object name for `hero`. MCP `ashen_frame` takes the same subject. Framing aims a static camera at the selected moment and replaces camera tracks in the new revision. For a moving shot, follow the joints or animate the camera separately.

## Direct a performance

In JSON, put controls under the object's `person` key. The material color sets the jacket. The object carries the seed and placement. Here is a complete object for a scene with a material named `jacket`.

```json
{"shape":"person","material":"jacket","seed":2,"position":[0,0,0],"rotation":[0,0,90],
 "person":{"motion":"walk","cut":"bun","look":-18,"smile":0.3}}
```

In Python, place the same controls directly on `s.person()`. The returned instance exposes the posed joints in world space. This short tracking shot follows the walk without having to calculate its speed.

```python
DURATION = 3

def build(s, t):
    hero = s.person(name="hero", seed=2, motion="walk", heading=90,
                    cut="bun", color="#206175", look=-18, smile=.3)
    x = hero.joints["pelvis"][0]
    s.camera((x+1, -3.8, 1.1), (x+.25, 0, .93), 36)
    s.add("box", "#bda592", (0,0,-.1), (16,16,.1))
```

The figure starts at ground height and faces −Y. A 90° heading turns it toward +X. Use `pos` and `heading` in Python, or `position` and Z rotation in JSON. Left and right belong to the character. Reuse the seed, proportions and colors to preserve identity between shots.

| Control | Values and intent |
| --- | --- |
| `motion`, `tempo`, `phase` | `idle` (default), `walk` or `run`. Tempo is a multiplier from 0.1 to 3. Phase offsets the cycle by 0 to 1. |
| `in_place` | Default false. The figure advances automatically. Use true for a treadmill or to animate the root yourself. |
| `height`, `build`, `shoulders`, `hips` | Nominal height 1.35–2.25 m, default 1.75. Build 0.72–1.48, shoulder and hip widths 0.75–1.32. Each multiplier defaults to 1. |
| `jaw`, `style` | Jaw width −1 to 1. Style 0 to 1 increases the relative head and eye size and softens the nose. Both default to 0. |
| `skin`, `hair`, `eyes`, `trousers`, `shoes` | Six-digit hex colors with a leading #. Use `cut` for `swept`, `bun` or `none`. |
| `look`, `nod` | Head turn −85° to 85° and pitch −40° to 40°. Positive values turn toward the character's left and tilt up. |
| `gaze`, `blink` | Pair of horizontal and vertical iris offsets from −0.65 to 0.65. Positive moves toward local +X and up. Blink 0 opens, 1 closes. Omit either control to keep its automatic motion. |
| `smile`, `brow` | −1 to 1. Raise mouth corners or brows with positive values. |
| `left_wrist`, `right_wrist` | XYZ offsets from the respective shoulder in local metres at nominal height. Each axis accepts −1 to 1. Reach clamps to 0.075–0.569 m before overall height scaling. Omit for the normal arm swing. |

### Timing and placement

- At default height and tempo, a walk travels 1.16 m in 1.04 s and a run travels 1.82 m in 0.72 s. Distance per cycle scales with height. Tempo changes the cycle duration. Adding another translation track adds to the travel.
- `joints` includes `eyes` (one aim point), `head`, `chest`, `pelvis` and left and right `shoulder`, `elbow`, `wrist`, `hip`, `knee` and `ankle`, for example `left_wrist`. Use the wrist to attach a prop or the eyes to frame a close-up. A camera locked to eye height will inherit the bounce of each step.
- Keyframe `look`, `nod`, `gaze`, `blink`, `smile`, `brow` or either wrist. Put tracks at the scene root. The example walk already animates `look`, so change its track to redirect the face. Try the eyes leading the head by a few frames.

```json
{"tracks":{"objects.hero.person.gaze":[[0,[0,0]],[0.3,[0.35,0]],[1,[0,0]]],
           "objects.hero.person.look":[[0.3,0],[1,22]],
           "objects.hero.person.left_wrist":[[0,[0.07,0,-0.54]],[1,[0.18,-0.36,0.16]]]}}
```

## Two editable 4K60 shots

```sh
./run.sh shot examples/afterglow.py board
./run.sh shot examples/afterglow.py render --size 4k --fps 60 --codec h264
./run.sh shot examples/crossing.py board
./run.sh shot examples/crossing.py render --size 4k --fps 60 --codec h264
```

**Afterglow** coordinates gaze, blinking, a head turn and a smile against a procedural night sky. **The Crossing** tracks the same character over a reflective salt flat. Both use native raster resolution and silent video. [Inspect the take](STUDIO.md#verify-a-take) before delivery.

### Current limits

Body movement uses analytical joint placement on level ground. The rig has no terrain collision, physical balance solver, grasping or finger animation. The jacket, trousers and shoes follow the body. Hair keeps its shape. Extreme proportions or wrist targets can intersect the body. Inspect a side view and intermediate poses. Facial controls cover a closed mouth, with no speech or lip sync. Skin uses a lighting approximation. This pass targets animated portraits and full-body shots. It does not reproduce photoreal people.

Each detailed figure uses roughly 100,000 triangles. The 750,000-triangle [JSON budget](STUDIO.md#scene-format) includes the set. Run `agent validate` on the whole scene. Python can build larger scenes at a cost in memory and render time.
