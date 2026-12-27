# What can Ashen make on a Mac?

[Set up once](ONBOARDING.md) · [Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Troubleshooting](MAC.md#troubleshooting)

## Choose a route

| The user wants | Use | Start with |
| --- | --- | --- |
| A first picture from one shape | [Size, defaults and a framed scene in both languages](STUDIO.md#python-shots) · [Floor and falling key](examples/last_step.py) | `./run.sh agent describe object bottle` |
| A scene built from shapes, camera moves or precise edits | JSON through the CLI or [18 MCP tools](STUDIO.md#all-18-tools) | [Minimal scene](examples/start.json) · [Animated scene](examples/halo.json) |
| A camera that banks round obstacles and reaches places on time | [Camera flight](DIRECTING.md#camera-flight) with `camera.fly` or `s.fly` | [Flight](examples/flight.json) |
| Fly past a dial as it forms and breaks | [Flights across a cut](DIRECTING.md#camera-flight) | [Orrery](examples/orrery.py) |
| A note from someone watching in the Mac app | [Listen for a spot and a request](STUDIO.md#what-they-pointed-at) | `./run.sh agent listen --wait 600` |
| Write notes on any film in the Mac app and change things by hand when you have its Ashen scene | [Open a film and change it](MAC.md#open-a-film-and-change-it) | `./run.sh app` |
| Several moments on one sheet, or a count before drawing | [Preview](STUDIO.md#look-at-several-moments-at-once) · [Add `--dry-run` to count](STUDIO.md#check-a-shot-without-a-picture) | `./run.sh agent preview halo --at 0,1,2` |
| A whole film of several shots, with music, titles and copies to share | [One command, repeated](FILMS.md). It draws, joins, scores and watches the film, and says what a person would notice. | `./run.sh agent film lightkeeper` |
| To know how a movie looks and sounds without playing it | [One picture of the whole movie, and what stands out](FILMS.md#watch-any-movie) | `./run.sh agent watch movie.mp4` |
| To change the color, place, light or lens of a shot by name, without touching its code | [`HAND`](STUDIO.md#change-a-shot-by-name) in a Python shot. The Mac app writes it when the user changes things there | `./run.sh agent describe HAND` |
| To name a thing in a picture and find where to change it | [What they pointed at](STUDIO.md#what-they-pointed-at) · [Bays](examples/bays.json) | `./run.sh agent point TAKE .68 .45` |
| A whole picture turned into a place the camera flies through, with the people in it breathing and blinking | [A picture as a place](PICTURES.md#a-whole-picture-as-a-place) | `./run.sh agent bring citadel` |
| A drawing or photo turned into a figure that walks, waves or dances | [One command, repeated](PICTURES.md) | `./run.sh agent bring fox` |
| A person or character you have pictures of from several sides, as a figure that matches each picture and moves | [Put them in a folder](PICTURES.md#a-person-from-several-pictures). With too few, the answer has the words to get the rest drawn. | `./run.sh agent bring FOLDER` |
| A model made in Blender, Maya or bought in a store, up to millions of polygons, with its pictures, bones, clips and face shapes | [Bring in its `.glb`, `.gltf`, `.fbx`, `.obj`, `.stl` or `.ply` file](MODELS.md) | `./run.sh agent bring robot.glb` |
| A lifelike person, an animal or any object made from scratch, standing, walking or flying | [Sculpt it with one command, repeated](SCULPTING.md) | `./run.sh agent sculpt sam --start person` |
| A finished, dressed person to begin with, and a face changed place by place | [Copy the traveler](SCULPTING.md#start-with-a-person), then [move the chin, eyes or lips by centimetres](SCULPTING.md#change-a-face-by-its-places) | `./run.sh agent sculpt mia --start traveler` |
| A sculpted person who looks like the one in a picture | [Mark the same places on both, and Ashen shapes and colors it to fit](SCULPTING.md#make-it-look-like-a-picture) | `./run.sh agent sculpt sam --set '{"match": {"face": {"picture": "face.jpg"}}}'` |
| The pose, build and clothes colors of a person in a picture | [Mark the joints and draw the outline, and the figure stands and fills out the same way](SCULPTING.md#the-whole-figure) | `./run.sh agent sculpt sam --set '{"match": {"body": {"picture": "standing.jpg"}}}'` |
| A sculpture, a figure, a model or a scene in Blender, a game engine, a web page or on an iPhone, with its bones and moves | [One `.glb` or `.usdz` file](MODELS.md#open-it-somewhere-else) | `./run.sh agent export sam` |
| Crowds with editable people, draped clothing, companions and timed moves | [Flying cape](examples/mantle.py) · [Winter street](examples/folk.json) · [Crowds](CHARACTERS.md#crowds) · [Pavement](examples/pavement.json) · [400 walkers](examples/crowd.json) | `./run.sh agent board crowd` |
| Balance a clothed person through a lift, drink from a named cup or write a deed | [Deeds](CHARACTERS.md#deeds) · [Interval](examples/interval.py) | `./run.sh agent describe verb drink` |
| Give an animal a spine, feet, coat, markings, a face and a gait, or make one that does not exist | [Other joints](CHARACTERS.md#other-joints) · [Creatures](examples/creatures.py) · [Hound](examples/hound.py) · [Paces](examples/paces.py) | `./run.sh agent describe rig dog` |
| Knees, tendons, hocks, hooves, horn and antlers, for a horse, a deer, a camel or anything with bones | [Under the skin](CHARACTERS.md#under-the-skin) · [Deer and camel](examples/herd.py) | `./run.sh agent describe under` |
| Give a measured body a seat, a step or a hand target | [Measured bodies](CHARACTERS.md#measured-bodies) · [A salute](examples/salute.json) | `./run.sh agent describe goal.wave` |
| Fit a body in centimetres and kilograms, pose it or share a walk cycle | [Measured bodies](CHARACTERS.md#measured-bodies) · [Four walkers](examples/body.py) | `./run.sh agent describe body athlete` |
| Cut a cloth from its weight, weave and bend | [Two walkers](examples/twill.py) · [Fabrics](CHARACTERS.md#dressing-a-walker) | `./run.sh agent describe fabric denim` |
| One shirt on different bodies, sized in cm | [Two builds](examples/fitted.json) · [Crowds](CHARACTERS.md#crowds) | `./run.sh agent describe wear shirt` |
| Sew panels, hang a mantle or hold a cup | [Mantle and apron](examples/selvedge.json) · [Crowds](CHARACTERS.md#crowds) | `./run.sh agent describe wear mantle` |
| Wrap a scarf, shawl, turban or sash | [Dressing a walker](CHARACTERS.md#dressing-a-walker) | `./run.sh agent describe wear scarf` |
| Part, curl, wet or tie hair and trim a beard | [Cuts](CHARACTERS.md#hair) · [Parting](examples/parting.json) | `./run.sh agent describe hair bob` |
| Settle cloth over skin, set friction or soak a coat | [Downpour](examples/downpour.json) · [Crowds](CHARACTERS.md#crowds) | `./run.sh agent describe wear "a long raincoat, too big, soaked"` |
| Cut clothes, fit shoes and tie up hair | [A pair](examples/tailor.json) · [Crowds](CHARACTERS.md#crowds) | `./run.sh agent describe wear trainers` |
| Keep a face through childhood, adulthood and old age | [Three ages](examples/growing.json) · [Wishes](CHARACTERS.md#crowds) | `./run.sh agent describe wish "boy of 7"` |
| Draw a face by number, change its proportions or follow it through life | [Close up](examples/faces.json) · [Crowds](CHARACTERS.md#crowds) | `./run.sh agent describe who 45` |
| Shape a head from landmarks and direct its expression | [Faces and feelings](CHARACTERS.md#faces-and-feelings) · [Listening](examples/listening.py) · [Speaking](examples/answer.json) | `./run.sh agent describe feel tired`
| Mix feelings and time a glance, smile and reply | [A reply](examples/reply.json) · [Faces and feelings](CHARACTERS.md#faces-and-feelings) | `./run.sh agent describe feel "tired but amused"` |
| A walker from a sculpture with a new haircut and clothes | [Portrait](examples/portrait.py) · [Crowds](CHARACTERS.md#crowds) | `./run.sh agent describe who person` |
| A person, a portrait or a walk | [Measured characters](CHARACTERS.md) through JSON, MCP or Python | [Editable person](examples/person.json) · `./run.sh agent board person` |
| A directed walk with sound | [Walk, turn, climb, sit and stand](CHARACTERS.md#direct-a-route) | [Arrival](examples/arrival.json) · `./run.sh agent render arrival --footsteps` |
| A hand gesture | [Direct individual fingers and palm rotation](CHARACTERS.md#inspect-a-hand) | `./run.sh agent call < examples/gesture.request.json` |
| Pick up and set down an object | [One or two hands](CHARACTERS.md#pick-up-a-prop) · [Mug](examples/pickup.json) · [Carrier](examples/carrier.request.json) | `./run.sh agent board pickup` |
| Match action across angles | [Cuts, lens breathing and focus](DIRECTING.md) | `./run.sh agent board reverse --quality film` |
| Dark interior to sky at 4K60 | [SDR, HDR and geometry reuse](DIRECTING.md#preserve-detail-on-delivery) | `./run.sh agent board daybreak` |
| Walk with a load and turn into wind | [Terrain, balance, hair and coat](MOVEMENT.md) | `./run.sh agent inspect windwalk --at 2.63` |
| Hair and clothes that swing and blow | [They move by themselves, and `light.wind` blows them](SCULPTING.md#hair-and-clothes-that-move) | `./run.sh agent sculpt mei --move run` |
| Speak, pause and smile | [Mouth keys and voice](PERFORMANCE.md) | `./run.sh agent render dialogue --size draft --mix @examples/dialogue.mix.json` |
| Drop a prop on a table | [Gravity, bounce and impact sound](DYNAMICS.md) | `./run.sh agent render keyfall --impacts` |
| Shatter a pane or build a tower on the beat | [Build and break](DYNAMICS.md#build-and-break) | [Beacon](examples/beacon.json) · `./run.sh agent render beacon --impacts` |
| Splash through water | [Wind, vegetation and spray](DYNAMICS.md#walk-into-shallow-water) | `./run.sh agent board shallows` |
| Break stones, drop water over a ledge or prune a street tree | [Land](STUDIO.md#land) · [At the falls](examples/ledge.py) | `./run.sh agent describe scree,boulder,falls,avenue` |
| Shape both sides of a rock arch and plant along a camera move | [Land](STUDIO.md#land) · [Rock gate](examples/rock-gate.py) | `./run.sh agent describe arch` |
| Raise peaks, cut a pass, flood a valley or start from hills, a desert, a canyon or an island | [Land](STUDIO.md#land) · [A climb](examples/high-pass.py) · [Inlet](examples/inlet.json) | `./run.sh agent describe land,alps` |
| A tree growing, a forest or a hillside covered in stones | [Plants and cover](STUDIO.md#plants-and-cover) · [Oak at sunset](examples/growth.json) · [A walk through birches](examples/birches.json) | `./run.sh agent describe s.plant,s.cover` |
| Draw a leaf, grow your own tree or layer the ground under it | [Plants and cover](STUDIO.md#plants-and-cover) · [Copper leaves over ferns](examples/copse.json) | `./run.sh agent describe fir,meadow,s.ground` |
| Keep detail in a moving shot | [Metal Film](STUDIO.md#fast-motion) gathers light from earlier and later frames | [Sidewalk](examples/sidewalk.py) |
| Soft shadows and fine edges | Set [lamp radius](STUDIO.md#lamps) for softness and [samples](STUDIO.md#fast-motion) for edges in Metal Film | [A passing shadow](examples/lamplight.py) |
| Coloured light bouncing off walls | [Lamps](STUDIO.md#lamps) in Film on a ray tracing Mac | [A flickering light](examples/embers.py) |
| Hundreds of glowing things | [Lamplight](STUDIO.md#lamps) from `emission=4` in daylight | [Lanterns](examples/lanterns.py) |
| Two suns, a ringed planet, low mist or light under water | [Write a sky](STUDIO.md#daylight) with `s.light(bodies=...)` or start at `./run.sh agent describe sky` | [Orbit](examples/orbit.py) |
| Sow fields, line them with hedges and leave the slopes to woods | [Plants and cover](STUDIO.md#plants-and-cover) · [Hill farms](examples/farmland.py) | `./run.sh agent describe farmland` |
| Cut a stream through a meadow and grow opposite leaves | [Brooks and banks](STUDIO.md#land) · [Leaf order](STUDIO.md#plants-and-cover) · [Stream](examples/brook.py) | `./run.sh agent describe brook,meadow,willow` |
| Follow the waterline with reeds, stones and driftwood | [Plants and cover](STUDIO.md#plants-and-cover) · [Shore](examples/shore.py) | `./run.sh agent describe shore` |
| Turn a wood to autumn, wet the soil or wear a path through moss | [Plants and cover](STUDIO.md#plants-and-cover) · [Leaf fall](examples/leaf-fall.json) | `./run.sh agent describe autumn,ground.moss,s.season` |
| Change the hour, weather or years since people left | [World](STUDIO.md#world) with `s.world("after rain")` | [Two centuries](examples/reclaimed.py) |
| Fire, smoke, waterfalls, breaking surf, rain, lightning or settled snow | [Fire, water and weather](STUDIO.md#fire-water-and-weather) with `s.volume`, `s.water`, `s.weather` | [Storm cove](examples/storm_cove.py) · `./run.sh agent describe volume campfire` |
| Sun, sky and bounced light from one hour | [Daylight](STUDIO.md#daylight) with `s.light(time=17.5)` | [One window](examples/window.py) |
| From streetlights to a sea of clouds | [Daylight](STUDIO.md#daylight) adapts in Film. Try `s.light(time=7, clouds="cumulus")` or `./run.sh agent describe cloud` | [Cloud sea](examples/cloud_sea.py) |
| Passing clouds, clear hills or a street from damp to puddles | [Daylight](STUDIO.md#daylight) with `s.light(time=18.2, clouds=.3)` · [Wet roads](STUDIO.md#city) | [After rain](examples/after_rain.py) |
| Glass and brushed metal | [Area light and refraction](OPTICS.md) | `./run.sh agent board glass --quality film` |
| Hear the floor change under a voice | [Footsteps, dialogue, room and ducking](SOUND.md#dialogue-and-room-sound) | `./run.sh agent call < examples/foley.request.json` |
| Music, effects or sound changes on an existing film | CLI or MCP with a preset, timed cues or original notes | [Sound guide](SOUND.md) · [Editable theme](examples/ashen_theme.json) |
| Original geometry, procedural motion, custom Metal or a custom audio callback | Trusted Python through the local CLI | [Short shot](STUDIO.md#python-shots) · [Complete film with music](examples/observatory.py) |
| A row, grid, ring or fence of one thing, or an orbit in one line | [Copies, groups](STUDIO.md#copies-and-groups) and [ways to move](STUDIO.md#ways-to-move) in JSON | [Corridor](examples/halo.json) |
| Thousands of moving copies, or cloth in the wind | [Swarms and cloth](STUDIO.md#swarms-and-cloth) in Python | [Standard](examples/standard.py) |
| Words on the picture: a title, a name, a caption | [Titles](FILMS.md#titles) in a film, `s.title()` in Python | `./run.sh agent film lightkeeper` |
| A sign, a logo, a poster or a screen that plays a movie | [Solid letters in any font, and pictures on panels](STUDIO.md#letters-and-pictures) in Python or JSON | [Titles](examples/titles.py) · `./run.sh shot examples/titles.py board --quality film` |
| Wind through a field, waves or anything that bends | [`MOVE` in Metal](STUDIO.md#custom-metal) in Python | [Meadow](examples/meadow.py) |
| Beams of light through dust, fog or a dark night | [`aim` on a lamp and `air` on the light](STUDIO.md#lamps) | [The Lightkeeper](examples/lightkeeper) |
| Glows, halos, beams, sparks and fire that stay smooth at any quality | [`light=True`](STUDIO.md#things-made-of-light) in Python | [Short shot](STUDIO.md#things-made-of-light) |
| A room lit by lamps, or a hologram, ghost or other see-through figure | [`lamps`](STUDIO.md#lamps) in JSON, [`MATERIAL` in Metal](STUDIO.md#custom-metal) in Python | [Short shot](STUDIO.md#custom-metal) |
| A multi-shot title sequence with a score | One Python timeline for geometry, lens, shaders and music | [Astra 6.3 guide](ASTRA.md) · [Source](examples/astra_tidal_engine.py) |
| A custom rendering loop, PNG sequence or reusable mesh | [Core](MAC.md#core-and-custom-scenes) | [Constructors](Ashen%20Core/API.md#constructors-and-limits) |
| Towns on land, roads out through the hills, a hall and local trades | [Spring Road](examples/spring_road.py) · [Towns](STUDIO.md#draw-a-house-or-a-town) | `./run.sh agent describe town mine` |
| Shop hours, rented rooms, upper walks and neon in the wet street | [Night arcade](examples/arcade.py) · [Rooms](STUDIO.md#draw-a-house-or-a-town) | `./run.sh agent describe room flat` |
| A shop for anything you can name, with its goods, people and neon that lights the street | [Mask Street](examples/masks.py) · [Copper](examples/copper.json) · [Shops](STUDIO.md#draw-a-house-or-a-town) | `./run.sh agent describe room masks` |
| Planted banks, retaining walls and a single city block in open country | [Hillside](examples/hillside.py) · [Towns](STUDIO.md#draw-a-house-or-a-town) | `./run.sh agent describe town hill` |
| Streets worn between destinations, plots filling over years and yards | [Harbour](examples/harbour.py) · [Houses and towns](STUDIO.md#draw-a-house-or-a-town) | `./run.sh agent describe town harbour` |
| Shop windows, signs, roof additions and streets cut into hills | [Shopfront](examples/shopfront.json) · [Houses and towns](STUDIO.md#draw-a-house-or-a-town) | `./run.sh agent describe sign blade` |
| Recessed doors, tiled roofs, weathered streets and traffic on curves | [Guild Lane](examples/guild.py) · [Houses and towns](STUDIO.md#draw-a-house-or-a-town) | `./run.sh agent describe flow cart` |
| Streets that fill and empty with the hour and the shops, on foot and on wheels | [Nightlife](examples/nightlife.py) · [Houses and towns](STUDIO.md#draw-a-house-or-a-town) | `./run.sh agent describe city bustle` |
| Neighbours by different builders, years and money, from all alike to no two alike | [Neighbours](examples/neighbours.py) · [Houses and towns](STUDIO.md#draw-a-house-or-a-town) | `./run.sh agent describe town.variation` |
| Your own houses, roof profiles, streets and canals | [Houses and towns](STUDIO.md#draw-a-house-or-a-town) · [Lanterns](examples/lanterns.json) | `./run.sh agent describe building timber` |
| A city with moving traffic, lit rooms and wet or snowy streets | [City](STUDIO.md#city) · [Metropolis](examples/metropolis.json) | `./run.sh agent board metropolis` |
| A park beside the avenue, a tower that rises and a car you drive | [City blocks](STUDIO.md#city) · [Aurora Drive](examples/aurora-drive.json) | `./run.sh agent board examples/aurora-drive.json` |
| The original eight-second city flight | Full repository with [Bridge](MAC.md#bridge) | `./run.sh photo` for the arch |

> Skim a dark lake at dawn, then rise to reveal a city of gold rings.

For this brief, use Python to place rings of different sizes along two banks, leaving a channel for the camera. Reuse one mesh, add `s.water()` and aim a low sun across it. In `build(s,t)`, ease the camera upward with `s.u`. Keep the skyline hidden behind a foreground ring until the rise. Check the reveal on a six-frame board, then preview the key moment at a larger size. A reflective lake can use the standard renderer.

## Discover what works here

Run from the checkout root. Ask for the full schema only when you need exact fields.

| Question | CLI | MCP |
| --- | --- | --- |
| Which GPU, ray modes, MetalFX and HEVC settings can I use? | `./run.sh agent capabilities` | `ashen_capabilities` |
| How do I build a minimal scene? | `./run.sh agent guide` | `ashen_guide` |
| Which fields can I animate, and what are their ranges? | `./run.sh agent schema` | `ashen_schema` |
| Which actions and arguments are available? | `./run.sh help`, `./run.sh agent --help`, `./run.sh shot --help` | `tools/list` |
| How can I request just one field? | `./run.sh agent describe render quality` | Read `quality` in the render input schema |

Agents with local process access can use [one JSON request](STUDIO.md#one-json-request) through `./run.sh agent call`. The [lake example](examples/lake.request.json) contains a complete three-second movie request with sound.

For [MCP over stdio](STUDIO.md#connecting-an-mcp-client), launch `./run.sh agent serve`. Pass a JSON object, built-in name or saved revision. On Mac, `ashen_bring` also reads local [pictures](PICTURES.md) and [models](MODELS.md) by path. Scene files, stdin, Python, custom shaders and audio callbacks require shell access. Review scripts before running them, even for a dry run.

## Build and animate

| Technique | Controls |
| --- | --- |
| [People](CHARACTERS.md) | `person` in JSON or `s.person()` in Python. Adjust build, waist, muscle volume, leg length and stride. Animate grips, wrists, gaze and expression. Inspect feet and timing with `agent inspect`. |
| [Places from pictures](PICTURES.md#a-whole-picture-as-a-place) | `place` in JSON or `s.place()` in Python. Depth, hidden parts painted in, seven camera moves and seven kinds of life. |
| [Figures from pictures](PICTURES.md) | `figure` in JSON or `s.bring()` in Python. Up to 12 timed moves that add up, single joints with `pose`, and the light of the picture or of the scene. |
| [Sculptures](SCULPTING.md) | `sculpture` in JSON or `s.sculpt()` in Python. Solid shapes from plain strokes with skin, eyes, hair, fur, hanging cloth, scales and hard edges. Bones are found from the strokes, so it takes the same `do`, `pose` and `life` as a figure. |
| [Models from other programs](MODELS.md) | `model` in JSON or `s.model()` in Python. Clips that follow or blend into each other, face shapes, single bones with `pose`, crowds, and materials you can set by name. |
| [Letters and pictures](STUDIO.md#letters-and-pictures) | `text` and `picture` in JSON, `s.text()` and `s.picture()` in Python. Any font on the Mac with depth and a bevel, whole or letter by letter. Prints, see-through logos, and screens with `glow` that play a movie. Words over the picture with `s.title()`. |
| Shapes and scenery | `sphere`, `ring`, `box`, `cylinder`, `land`, `plant`, `terrain`, `city`, `building`, `car`, `sparks`, `mug`, `carrier`, `key`, `bottle`, `pool`, `spray`, `reeds`, `dust`, `smoke`. Use `tube` on rings, `count` for populations and `seed` for repeatability. Check `./run.sh agent describe object shape`. |
| Custom models | Python `s.mesh` for indexed triangles. Pass reusable Core meshes to `s.add`. Use `lathe` for turned profiles, `prism` for extrusions and `Mesh` for custom normals. |
| [What things are made of](STUDIO.md#what-things-are-made-of) | `{"made":"rock","top":"moss","wear":0.4}` or `s.box(made="brick")`. Start from copper, marble, oak, denim or another word, [ask for changes](examples/matter.py) or give a photo and its width in metres. Mortar and snow shape nearby edges. Try `describe made granite`. |
| Materials and water | Hex color, roughness, metallic, grain, emission, reflection, [transmission, thickness, brush](OPTICS.md) and shadow casting. Metal and glass show what is around them in every preset. Use `light.reflection_z` with a reflective surface or Python `s.water()` for one level of water or wet floor, sharp or blurred by its `roughness`. |
| Lamps | Bulbs, tubes and spotlights. For more than 64 use daylight in Film on a ray tracing Mac. [`lamps`](STUDIO.md#lamps) in JSON or `s.lamp()` in Python. |
| Atmosphere | Sun direction, color, power and softness, ambient fill, dust that shows shafts of light, distance fog, horizon and zenith colors, clouds and stars. |
| Camera and motion | Eye, target, vertical field of view, XYZ translation, rotation and scale. [JSON tracks](STUDIO.md#scene-format) support linear or smooth interpolation for camera, light, transforms and numeric material fields, and [orbit, follow or fly a path](STUDIO.md#ways-to-move) in one key. Python adds clipping planes and arbitrary per-frame logic. |
| [Custom Metal](STUDIO.md#custom-metal) | `COMMON` for helpers, `SKY` for the background, `MOVE` to bend meshes on the GPU, `MATERIAL` for textures, see-through and unlit surfaces, `SURFACE` for tagged effects and `POST` for screen effects. Traced hits use Core materials. |
| [Music and sound](SOUND.md) | Add `--soundtrack auto` on render. Use `agent sound` for a WAV or `agent score` to revise audio without redrawing. Compose with three synthesized voices, place 21 kinds of cues or use local clips. [Python shots](STUDIO.md#python-shots) can supply samples through `score(t)`. |

A [JSON shot](STUDIO.md#scene-format) takes 0.1 to 60 seconds, up to 128 objects and 64 materials. The base mesh budget is 750,000 triangles. A request fits in 1 MiB. Python shots accept durations up to 3,600 seconds. A [film](FILMS.md) joins up to 200 shots. Rendering is offline. [Measured timings](MAC.md#performance-on-the-m5-max)

## Direct, revise and deliver

The commands below follow `./run.sh agent`. Substitute a scene name, JSON file or revision for `SCENE`. For Python, use `./run.sh shot FILE.py` followed by `inspect`, `preview`, `board` or `render`.

| Goal | Action |
| --- | --- |
| Read, validate or [revise](STUDIO.md#edit-without-losing-a-take) | `read SCENE`, `validate SCENE`, `edit SCENE --patch @changes.json`. Keep the returned revision for the next call. |
| Check composition | `inspect SCENE --at 1` projects bounds, shows how much of each object is hidden and tells [what a viewer would notice](STUDIO.md#what-a-viewer-would-notice), such as a face behind a pillar. `frame start --subject orb --fill .75` saves a static camera in a new revision. |
| Check motion and fine detail | `board SCENE` shows six moments. `preview SCENE --at 1 --size hd` shows one. Choose a time within the shot. Both are SDR. |
| Control motion and focus | [Film](STUDIO.md#film-and-focus) is the default at every size. Set shutter angle, lens opening, focus distance, bloom and detail. [Moving focus example](examples/escapement.py) |
| Break one thing into many | [Sunburst](examples/sunburst.py) swaps a falling sphere for a spray of gold. [Name both](STUDIO.md#fast-motion) so each shows for its part of the exposure. |
| [Smooth curves and round edges](STUDIO.md#automatic-geometry) | Applied automatically to Studio spheres, rings, boxes and cylinders. Use `--geometry original` for a faceted look. |
| Choose [lighting and quality](STUDIO.md#choosing-render-quality) | `standard` for fast native raster. For ray reflections and one diffuse bounce choose `quick` (50% per axis with MetalFX), `cinema` (4 native samples) or `master` (8 native samples). |
| Tune the image | [Override](STUDIO.md#overrides-and-planning) lighting, GI samples, spatial scaling, exposure and MSAA. Repeat quality flags on each draw. Check [which flags each action accepts](STUDIO.md#which-arguments-go-where). |
| Plan the movie | `render SCENE --quality cinema --size 4k --fps 60 --dry-run` reports internal and output dimensions, frame count and format. Remove `--dry-run` to export. [4K60 example](STUDIO.md#a-4k60-shot) |
| Choose [delivery](STUDIO.md#output) | Wide, portrait, square or exact pixels. Draft, HD, full HD or 4K at 24, 25, 30, 50, 60 or [120 fps](STUDIO.md#render-at-120-fps). H.264 SDR MP4 for sharing, HEVC SDR MP4 for smaller files, ProRes 422 SDR MOV for editing or HEVC Main 10 PQ MP4 for HDR. |
| [Verify the take](STUDIO.md#verify-a-take) | Open the returned file and receipt. Check framing, dimensions, duration, playback rate and audio. Keep the scene or script and dependencies for revisions. |

## Other Mac workflows

Run the commands below with `./run.sh` from the checkout root.

- **[Core](MAC.md#core-and-custom-scenes)** — `core render` and `core sequence` use `colonnade`, `courtyard`, `mobile` or `meridian`. Control size, time, light and view. Use a fresh output path. `core doctor` checks shadows. `script FILE.py` runs a trusted Core program. [Ordered passes](mac/ashen_core/ordered_v1.py) support custom stages and sample timing.
- **Gallery** — `gallery shot "Take 1"` or `gallery scene "Take 2"` creates editable examples in `takes/gallery/`. Add `--film` for a movie. Run `./run.sh gallery` to rebuild the local gallery.
- **[Bridge](MAC.md#bridge)** — `still`, `preview`, `photo`, `gate`, `crossing` and `full` use a dedicated renderer. Adjust camera and lighting with `--edit`. Export PNG, MP4 or WebM. Use `compare` for two takes and `encode` to recover an MP4 from completed frames. Studio presets apply to Studio shots only.
- **[Engine internals](MAC.md#code-map)** — source locations for the renderer, shaders, agent tools, Bridge and video encoding. [Windows kits](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md) have separate setup instructions.
