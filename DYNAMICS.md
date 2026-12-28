# Pieces, drops, shallow water and wind

Use `build` and `break` to assemble or shatter things. Use `drop` for a prop landing intact. For open water, rain or snow see [water and weather](STUDIO.md#fire-water-and-weather).

## Build and break

Put `"build": 2` on a solid, text, copies, a group or a model with a closed mesh. Pieces fly in from beyond the frame, heavy ones first in each course. At 2 seconds the original stands there. With `"break": 3` it comes apart a second later.

```json
{"shape":"box","material":"glass","scale":[2,0.04,1.6],
 "build":{"from":0,"to":2,"beat":120},"break":{"at":3,"hit":[0.4,0,1]}}
```

Set `beat` from 1 to 600 beats per minute, counted back from the last landing. Or give up to 128 landing times in increasing order after zero, as in `"build":{"cues":[0.5,1,1.75]}`. The blow runs out from `hit` in world metres. For glass shards break a single pane with `transmission` above 0.2 and thickness under 18% of its shorter side. For a tower put the windows and floors in the same group so they fall together. Try [Beacon](examples/beacon.json) with `./run.sh agent render beacon --size draft --impacts` to hear the landings.

In Python use `s.add("sphere", "#bd6941", (0,0,1), .5, build=2, breaks=3)`. The same two arguments work on `s.mesh`, `s.text`, `s.swarm` and `s.model`, or around several calls with `with s.group(build=2, breaks=3):`.

Put `build` and `break` on the group for one event or on its parts for separate events. Choose one level. The break can be at the last landing or later.

Pieces take their shape and placement at the last landing or the blow. They settle on a level floor and can overlap one another. Open shells may leave gaps.

## Drop a prop

[Keyfall](examples/keyfall.json) follows a 180 g brass key released 25.5 cm above a wood desk. Its initial velocity carries it across the surface. The camera follows the first impact and settles over the key.

```sh
./run.sh agent inspect examples/keyfall.json --at 0.34
./run.sh agent inspect examples/keyfall.json --at 1
./run.sh agent render examples/keyfall.json --size draft --fps 60 --impacts
```

The first impact in Keyfall is near 0.308 s. At 0.34 s `framing.key.drop.phase` is `bounce`. Use `"impacts":true` in a render request. For silence use `--soundtrack off` on its own. Check `framing.key.drop` for the current phase, position, velocity, time of rest and each contact's time and normal impulse. `plan.impact_cues` counts generated cues. `plan.sound.cues` in the render receipt lists the synthesized click and thump at each audible contact. They sound [from where the contact is in the picture](SOUND.md#follow-a-character), and quieter in a wide shot.

Set `drop` on an object in the scene. This fragment assumes a material named `brass` and an object named `desk`.

```json
{"shape":"key","material":"brass","position":[-0.096,-0.02,0.28],
 "drop":{"support":"desk","at":0.08,"mass":0.18,"velocity":[0.45,0.06,0],
         "restitution":0.31,"friction":0.062}}
```

| Field | Meaning |
| --- | --- |
| `support` | Required ID of a stationary, unrotated box outside groups and copies. Its top face supports the drop. |
| `at` | Release time from 0 to 60 seconds, before the end of the shot. Default 0. The object waits at its initial transform before release. |
| `velocity` | Initial XYZ velocity in m/s, −30 to 30 on each axis. Default zero. |
| `mass` | 0.001 to 500 kg, default 0.12. Changes the momentum transferred and impact sound level. Gravity accelerates all masses equally. |
| `restitution` | Fraction of normal speed retained on rebound, 0–0.85. Default 0.26. A rebound slower than 0.055 m/s settles onto the surface. |
| `friction` | Coulomb friction coefficient, 0.01–2. Default 0.4. Slows tangential motion on each hit and through the final slide. |

In Python add `s.floor()` first, then `s.add("key", "#efb049", (0,0,.28), drop={"support":"floor","mass":.18})`. To shatter it too give `break` in JSON or `breaks` in Python. At the blow `drop.phase` becomes `broken` and the contact list stops.

A `key`, `box`, `cylinder`, `sphere`, `ring`, `bottle`, `mug` or `carrier` can drop. Set position, rotation and scale once. Leave off their tracks. The engine calculates the support height from the lowest transformed vertex. Each arc is evaluated directly at the requested time, including motion-blur samples. The model keeps orientation fixed and assumes a flat, sharp-edged support. The footprint must fit from first contact until it rests or the shot ends. Widen the support if the engine reports an edge crossing. Tumbling, rolling, other obstacles and body-to-body collisions are outside this model.

## Walk into shallow water

[Shallows](examples/shallows.json) links the same walker to concentric waves and droplets. Scrub just after a foot lands.

```sh
./run.sh agent preview examples/shallows.json --at 0.6
./run.sh agent board examples/shallows.json
./run.sh agent render examples/shallows.json --size draft --fps 24
```

For a ring timed to a dropped prop, read `framing.key.drop.impacts[0].at` and inspect the position at that second. On [open water](STUDIO.md#fire-water-and-weather) try `s.water("lake", ripples=[[0,0,.308,1]])`. Replace XY and the start second with the contact point and time. Wakes and ripples share eight slots, wakes first.

Use a `pool` with its center at the waterline. The default patch spans 3 × 3 m. Set `light.reflection_z` to its height and give it a reflective material. Position a `spray` emitter at the same center, with the same scale. Set `casts_shadow` to false on both. Use a separate bright material for the droplets.

- **Automatic landings.** Set `"splashes":"hero"` on both emitters, using the ID of a `person` outside groups and copies with a [route](CHARACTERS.md#direct-a-route). The solver locates the center of each planting foot. It accepts up to 64 landings inside the footprint, with the sole between 20 cm below the surface and 1 mm above it. Keep the emitter stationary. Use fixed character placement with a Z heading and a flat crossing. The emitter follows the authored route before terrain correction.
- **Directed splashes.** Alternatively set `"splashes":[{"at":0.4,"xy":[0.1,-0.2],"strength":1}]`. Use up to 32 events. `at` runs from 0 to 60 seconds. XY offsets are −500 to 500 metres from the emitter on each axis. Strength ranges from 0.05 to 2. One packet of waves expands at 0.8 m/s per event. Droplets follow gravity and drift with the wind. Up to three successive bursts overlap.
- **Wet fabric.** In JSON scenes, a pool darkens leather and fabric on a `person` without `do` or `rig`. It affects only the area inside the pool near and below the surface. The effect follows the current pose. It holds for people and pools in groups and copies. Copies of one person share their shoes, which look wet when every copy stands in water. It does not preserve wetness after leaving the water. The waves and spray are visual responses without buoyancy or fluid forces.

## Share a breeze

Set `light.wind` to an XY vector in metres per second, −60 to 60 on each axis. Positive X carries airborne particles toward +X. The same wind moves [hair and clothes](SCULPTING.md#hair-and-clothes-that-move). Use an `objects` entry for each effect and set `position`, material, `seed` and `count` as needed. Choose 1–4,000 elements per emitter, default 256. Keep the emitters aligned to the world. A low count is usually enough for a first board.

| Shape | Behaviour |
| --- | --- |
| `reeds` | Tapered strips rooted over a one-metre square. XY scale changes coverage. Z scale changes height. Gusts bend the tips downwind. |
| `dust` | Small moving specks over a scaled source volume. Try warm, slightly emissive grains in backlight. |
| `smoke` | A widening plume of rising particles. For a cloud with depth try [a volume](STUDIO.md#fire-water-and-weather) with `s.volume("smoke")`. Scale enlarges the whole plume. It casts no shadow. Its visibility in reflections and through glass depends on the renderer. |
| `spray` | A pool's droplets, with wind drift increasing through each flight. |

For a separate [cloth sheet](STUDIO.md#swarms-and-cloth) in Python use `studio.cloth`. Give `Cloth` faces and `apart=.004` to keep folds 4 mm apart. For a closed body give `skin` its outward-facing triangles, then pass the points as `skin` to `record` or `step`. `away` defaults to 3 mm. Check `left` after a step for unresolved contacts. Use `rib` for an elastic hem.

For Python, set wind before adding effects. Explicit contact times let a shot coordinate water with custom geometry.

```python
DURATION = 2

def build(s, t):
    s.light(wind=(1.1, -0.16))
    s.camera((1.2, -1.3, 0.54), (0, 0, 0.1), 32)
    events = [dict(at=0.3, xy=[0, 0])]
    s.scene.reflection_z = 0
    s.add("pool", "#176375", reflection=0.85, shadow=False, splashes=events)
    s.add("spray", "#def8ff", count=360, shadow=False, splashes=events)
    s.add("reeds", "#78883e", (-0.65, 0.55, 0), count=150)
```
