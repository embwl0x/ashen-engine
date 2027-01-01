# Ashen improvement checklist

Start with the user's area and the shot beside it. For a JSON example use `./run.sh agent board examples/aurora-drive.json`. For trusted Python use `./run.sh shot examples/lamplight.py preview --at 1.5`. Keep camera, seed, times, size, quality and samples fixed across comparisons. Record the device, result and remaining limit. [Engine rules](AGENTS.md#other-requests) · [Shot guide](STUDIO.md)

## Open limits

### Streets and settlements

- [ ] [Night arcade](examples/arcade.py) · Compare shop windows from three distances at night. Distant walls glow gold and fittings repeat. A wet 24-frame pass regressed from 2.282 to 7.007 s. Mac OpenGL warned about textures and command buffers.
- [ ] [Hillside](examples/hillside.py) · Follow the climb from the doorstep. Retaining stone repeats and the traffic grid leaves square corners. Mac OpenGL fell back to software and stalled on the street.
- [ ] [Harbour](examples/harbour.py) and [Guild Lane](examples/guild.py) · Rise to 1 km. Detail changes in steps, roof groups repeat and fields look empty. Night exceeded 45 ms/frame at 1080p60 and some stills took over two seconds. Mac OpenGL warned on a ford.
- [ ] [Reclaimed](examples/reclaimed.py) · Check crowd spacing as the street empties and ivy at upper windows. The wood in OpenGL remains unchecked.
- [ ] [Aurora Drive](examples/aurora-drive.json) · Cross traffic can meet a car at a junction despite its reserved lane. In [Metropolis](examples/metropolis.json) check timed gaps, traffic and simplified room lights in traced reflections. The earlier trace omitted cars.
- [ ] Linux CI requests hillside, harbour and guild at 1 s. The full comparisons for those scenes and the arcade still need native Linux checks.

### Light, sky and surfaces

- [ ] [Lamplight](examples/lamplight.py) · At 1.5 s inspect hair tips, sun shadows, pavement and road glints. Check rock seams in the fjord. New meshes or daylight can force a full relight. The shutter can miss uncovered surfaces. For wet street windows compare `--at 0,1.5` on both paths. The first view affects building detail.
- [ ] [Lanterns](examples/lanterns.py) · Coloured shadows retain grain. Earlier M5 Max Film runs at 1080p60 took 103 ms/frame over the fjord, 94 dry, 119 wet and 115 by the wall. Twelve valley frames took 21.376 s. Recheck the street and valley against 60 and 80 ms/frame respectively.
- [ ] [Cloud sea](examples/cloud_sea.py) · Compare street to 3 km at dusk, night and dawn. Town size drives the glow. Check speckle beside the nose under coloured light in [a portrait](examples/reply.json). The 45 ms/frame target at 1080p60 is unverified.
- [ ] [After rain](examples/after_rain.py) and [Window](examples/window.py) · Plaster mottles, wet reflections sparkle and reflected windows lose detail. Mac OpenGL lacks off-screen bounce and gave lighter shadows. Native Linux daylight, clouds and lanterns need separate checks.
- [ ] [Orbit](examples/orbit.py) · Compare the ringed sky with and without a floor. Mean OpenGL versus Metal difference rose from 0.13 to 13.2 levels out of 255. Smoke can disappear in curved reflections. The wall view cost 380.6 ms/frame.
- [ ] [Matter](examples/matter.py) · Distant brick loses contrast. Wrap a picture round a sphere and check for a fold and Mac OpenGL texture warnings.
- [ ] Nine-lamp workshop · Use `s.lamp(..., show=True)` for a built-in bulb. Its mesh casts no shadow and stays out of ordinary ray tracing. For a separate bulb use `s.add(..., shadow=False, traced=False)`. Check Photo separately. Compare thin bars over a floor with geometry 10 km away. Edges roughen and a 4 mm sheet lost its shadow. Haze ends at the scene.
- [ ] Clear material over a lit background · Fewer than about 16 samples left grain. Check [Glass](examples/glass.json) against the [optical limits](OPTICS.md).

### Land and plants

- [ ] [Brook](examples/brook.py), [falls](examples/ledge.py) and [shore](examples/shore.py) · Surveys have one top and one underside. Watch for repeated flares, thin crowns and bright bank seams. Selecting copies on the CPU costs time. The six-second walk and four-second boat took 174.665 and 128.245 s at 60 fps Film. Mac OpenGL warned on wood textures.
- [ ] [Farmland](examples/farmland.py) and [Leaf fall](examples/leaf-fall.json) · Compare 30 cm to 2 km. Distant pieces share one grain size per layer. Fields and gravel lose contrast, hedges thin, crowns shimmer and fast leaves separate into samples. Planting and visibility cost time per site. Mac OpenGL fell back to software compilation on procedural ground.
- [ ] Large wood or town on Linux · Copies expand into triangles. Watch the [Linux geometry budget](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#what-differs-from-the-mac) as the view widens.

### Bodies, faces and motion

- [ ] [Reply](examples/reply.json) and [Growing](examples/growing.json) · At 1 m inspect bunched lower lashes, corners on the wet edge, rope-like braids, hair crossing ears or collars and an open neck in profile. Mac OpenGL showed thinner hair and broader shine.
- [ ] [Faces](examples/faces.json) and [Answer](examples/answer.json) · At 3 cm pores repeat and pupils have jagged edges. Young cheeks can pinch and age is hard to read on some shaved faces. Hairlines, portraits and hands remain stylized. Align voice and mouth keys manually.
- [ ] [Pavement](examples/pavement.json) and [Tailor](examples/tailor.json) · Approach from 30 m to 40 cm. Hair glitters and loses strands, neck seams show, shoulders puff, back hems break and grips can miss. Walkers omit custom sculpting strokes. The full comparison lacks native Linux evidence.
- [ ] [Interval](examples/interval.py) and [Paces](examples/paces.py) · Check full heel roll, toe-off, flight and hand clearance through each contact. A ladder needs rung centres, a bicycle needs hand and foot targets and partners can intersect.
- [ ] Clothed Interval and two people lifting a sofa · Recheck knees, resting hands, hidden grips and partner clearance. Hip and trunk moments and body masses are estimates. Finger contact is approximate. Check loose clothing against the body in [Arrival](examples/arrival.json).
- [ ] [Windwalk](examples/windwalk.json) and [Standard](examples/standard.py) · Extreme poses can break clearance. Strands intersect, flying hems can end in points and cloth can pass through itself. For a [sheet](STUDIO.md#swarms-and-cloth) with `apart`, start without crossings and check `left` after each step. Keep collision capsules in row order. Cross-platform simulation parity is unverified.
- [ ] [Keyfall](examples/keyfall.json), [Beacon](examples/beacon.json) and [Shallows](examples/shallows.json) · The key keeps its orientation on a flat box. Fragments can intersect in flight and at rest. Water and smoke approximate motion.
- [ ] Linux sculpture close-up · Compare a brow, backlit ear and fur in High. Shadows soften, less light comes through the ear and fewer tufts show. Without `--lifelike`, the eye and skin reflections omit nearby objects.
- [ ] Linux folds of an expression (`wrinkles`) · At half length they barely show, and on a young face in a front light only a little. The lines at the outer eye corners are very faint. Lines follow fixed places of a face. Older faces and unusual heads are untried. The Mac draws without them.

### Pictures, models and export

- [ ] [Multi-view figure](PICTURES.md#a-person-from-several-pictures) · Raise arms photographed hanging down. Check thickness, armholes, shoulder edges, straps, ear outlines, carried items against the leg and frayed colour on a swinging hem. Check the temples, hairline, neckline and ribs for stray marks. Sharpening can expose seams between views. Uneven source lighting can leave patches. Steep views and exports show the solid shape without view correction. On [Linux](PICTURES.md#several-pictures-on-linux) no view has that correction and no face is looked for, so compare the face and any print up close.
- [ ] [Fox](PICTURES.md) · Hidden sides have plain colour. An arm across the chest can pull the clothing behind it. In a [place](PICTURES.md#a-whole-picture-as-a-place), wide orbits can tear towers behind foreground objects. Hidden surfaces are inferred. Linux needs manual outlines.
- [ ] Rigged [model](MODELS.md) · Check axes, units and CPU skinning on large rigs. Pre-2011 FBX checks used converted copies. Dual quaternion skins use linear blending. Re-export glTF without Draco, meshopt or KTX2. Expand skinned instances and check omitted custom attributes.
- [ ] Painted glTF panel · Mac maps share UVs and transforms and repeat. Linux accepts UV sets 0–7. Check the edges of independently transformed signs. A moving sign differed at one pixel. Different resolutions cost separate storage. Map reuse needs the same read-only image and colour space. Writable video frames stay with one material.
- [ ] [Export](MODELS.md#open-it-somewhere-else) a walking sculpture and a street with signs · Read `left_behind`. Check distant walkers for sliding feet and Linux exports for plain walls and windows. Hair looked duller in earlier external views. [Connect](CONNECT.md#kinds-of-files) records scene round trips through Blender and Godot. Check animation playback separately in Blender, Unity, Unreal and on iPhone.

### Camera, review and speed

- [ ] [Flight](examples/flight.json) and [Avenue](examples/avenue.json) · Bounds can close gaps. Sampled motion misses sudden changes and shader motion. Inspect uses base geometry. Check clearance again at delivery size.
- [ ] [Halo](examples/halo.json) · Keep detailed cities, places, drops, splashes, grasp and ground contacts outside [groups and copies](STUDIO.md#copies-and-groups).
- [ ] [Sunburst](examples/sunburst.py) · Widely spaced samples can leave dots. Sudden swaps can require a pose per sample. Sky and POST still compile together. In [Daybreak](examples/daybreak.json) check compressed stars and HDR on a calibrated display. Display calibration is unverified.
- [ ] [Watch](FILMS.md#watch-any-movie) a fast cut and flickering lamp · The 480-pixel flicker check misses fine or faint changes. High rates can hide events between samples. Scene checks miss light, colour, blur and shader changes. Inspect the actual film. The 24-scene check used Mac hardware even for the Linux code.
- [ ] Single town still · Dependent steps limit gains from [crew](mac/studio/crew.py). Reduced resources on an M5 Max do not establish performance on a smaller Mac or Linux.

### Linux rendering and delivery

- [ ] Moving forest of glTF panels · Final corner storage grows with scene size. Transforms share within a batch. One mesh can exceed the 16,384-corner target. Separate rigs need deformation. Cutouts, visibility gaps, incompatible transforms, different materials and custom shaders split batches.
- [ ] 24 panels sharing large maps · Colour and data need separate uploads. Different encodings count separately. Decode buffers and one large input can exceed the retained texture budget. Upload needs a full host copy. Older saves can retain duplicate files. Reimport to refresh coverage.
- [ ] Stacked translucent panels · Eight-bit vertex alpha and 16 shadow thresholds limit coverage. Layer order can change grain. Distant filtered cutouts can lose thin features.
- [ ] [Glass](examples/glass.json) behind stripes · One resolved depth cannot describe nested glass or partial edges. Interior views assume one outward exit and index 1.5. A clipped entry can look like an exit. Off-screen stripes can end early. Frosted blur narrows near foreground objects. No caustics.
- [ ] Seven bright bars on a glossy floor · Screen rays miss hidden surfaces, narrow gaps, shallow relief and distant contributors. Occlusion, bounce and reflection reach stop at 1.6, 8 and 80 m. Planar reflections use a gradient for some metal and glass paths instead of a second refraction.
- [ ] Translate the floor, glass, sun and lamp thousands of metres · Large coordinates still lose precision in custom shaders, shadows, world materials and air. Close sun maps snap to the grid. Check thin cutouts and sun shafts. A camera move can force new maps.
- [ ] Low bulb over a plate · The 1–20 mm near plane can clip small objects. Flat-face correction misses detail below a texel. Alternating shadow exclusions can need over 48 draws per map. Soft shadows and geometry budgets constrain reuse.
- [ ] Nine competing bulbs · Only 48 lamp maps fit per turn, including six for an area light. Rotating lights can pulse when the set changes. Weak lamps can miss a turn. Atlases keep their largest allocation and growth waits on the GPU. Check noise around moving tubes and spot shadows. Inside a spot bulb the beam disappears. Perspective affects dust.
- [ ] Sky to glass at 4K · Once allocated, textures can stay resident. Clouds, custom skies and replacement shaders can bypass reuse. Dry runs give requested raster samples, which can differ from the allocation.
- [ ] [Warp](https://github.com/embwl0x/ashen-engine/blob/main/gpu/README.md) with moving boxes · Frozen meshes still cost the first build. Writable or moving geometry rebuilds. Animated material rows upload each frame. Check the actual backend before using OpenGL evidence for CUDA.
- [ ] [Titles](examples/titles.py) · Font fallback inside cursive words can break joins. Direction is per line. Wrap explicitly. Compare substitutions and reading order on the target system.
- [ ] Join variable-rate [Glass](examples/glass.json) clips · Match average rates. Different clocks need rounding and temporary copies. Delayed video can add a pass. Missing timestamps cannot be recovered. Reorder checks allow up to one second. Two MKV joins showed up to 125.33 ms error in framecrc despite demuxed times within 0.34 ms.
- [ ] Long Glass loop · Indexing still scans packets. Packet checks cannot prove every frame decodes or detect substitutions. A stalled encoder has no timeout. Check decoded peaks on a full-scale drum hit. An earlier Mac encode came back 1 dB over. Listen to eSpeak NG [dialogue](examples/dialogue.json) as well as checking levels. Earlier checks did not compare voices by ear.
- [ ] `--passes` · Each frame is posed and drawn once more. Films from a shot list, previews, boards and the Mac write none. A cutout a `SURFACE` hook makes after lighting stays solid, and so does the town a shot takes to pieces. Gaps between locks of hair stay at any strand width.

## Recorded checks

These are earlier comparisons, at the settings and on the machines used then. They do not certify a new build. Mac OpenGL means the Linux renderer running on a Mac. Native Linux results include Mesa llvmpipe and individual NVIDIA and Intel checks. Treat CUDA separately.

### Places, light and cameras

- [x] Metropolis at 640 × 360 differed by 1.05 levels out of 255 on average between Mac OpenGL and Metal on the first frame. The apparent jump at 1.875 s was traffic.
- [x] Dark tones of a [place from a picture](PICTURES.md#a-whole-picture-as-a-place) came out up to 8 of 255 levels too light on Mac and Linux. The citadel from its own camera is now 2.0 levels from its picture on average in Standard and 1.9 in Film, against 6.3 and 6.2.
- [x] A four-sample signal close-up on Mac OpenGL kept both lamp colours and the copy inside the displaced lens. Peak memory fell from 4.95 to 1.70 GB.
- [x] Aurora Drive ran by day and night on both Mac paths. Reviewed the arcade and hillside climbs across 144 frames each and the night cloud climb across 360.
- [x] Compared ten towns over four ages and three plans, eight stages of reclamation and six street hours. The noon grey card read 151, 152, 152.
- [x] Compared Film and Cinema on street and valley views. A 120-frame dry street move showed no obvious trails. Four sky pairs and a 200-person crossing were reviewed.
- [x] Compared 32 surface pairs. Darkening granite took grey from 129 to 90 and polishing raised the lamp spot from 138 to 169.
- [x] Reviewed 31 land pairs, a wood with 60,000 sites, a 480-frame rise over 133,000 sites and 48 frames from furrow to 2 km. The wood reused its sun maps.
- [x] Metal Film reduced neck speckle and cheek outlines. Against 64 draws at 1600 × 900 the single-draw mean channel error fell from 1.687 to 1.328 for the portrait and 1.954 to 1.792 for the wet street starting at zero.
- [x] Nine workshop lamps lit with one bounce. Compared moving disk highlights, brushed metal, bottle absorption, distant shadows, turning beams and haze at 1, 4 and 24 samples.
- [x] Chrome reflected clouds and stars in Film and Cinema. Reviewed raster metal, glass, water and clear unlit surfaces. Across 27 older stills the largest changes followed sampled area shadows.
- [x] [Attachments](STUDIO.md#riding-on-something) · Python position checks put the moving lid hinge and hand lantern within 1e-12 m of their calculated places. With 100 birds in reversed row order the wingtip of ID 42 stayed within 1e-6 m and kept its ID across three shutter samples. Checked camera coordinates in a crew helper and compiled the Metal MOVE helpers. Picture and audio playback remain unchecked.
- [x] Halo groups cut 87 written objects to 24. A single orbit key matched 49 earlier keys within 0.2 mm. A 4,000-copy still drew.
- [x] Planned 22 city streets. Avenue drew 48 frames with traffic. Flight reached two edited marks at 1.30 and 1.66 s. Reverse changed angle between frames 28 and 29 without blending.
- [x] Compared blended shutter poses with separate poses, including a 3,000°/s rotation that matched exactly. Reviewed Sunburst swaps, Standard through a lens and four moving city clips.
- [x] Compared 27 custom shader frames within one level. Models, letters, a movie, person, lamps, haze and titles drew together in Film and Cinema.

### People and objects

- [x] Compared three builds, seated reach, six hand poses, an 86-frame run, stairs and a 12° slope. Heel, sole and toe held on a 16 cm step.
- [x] Arrival completed its route at 6.3 s. Eight decoded steps landed within 1 ms with none while seated. The rug crossing counted two stone and two carpet steps.
- [x] Mug and carrier each held 37 full samples. Interval and the sofa lift held 47 and 200 wrist contacts with maximum fingertip gaps of 0.77 and 0.73 mm.
- [x] Windwalk carried 13 kg over uneven ground. Coat lag fell from 21.5° to zero through the turn. Reviewed moving curls, waves, a ponytail and a long coat.
- [x] Compared twelve faces, three viewing angles, six ages, expressions and backlighting. Nine fitted marks missed by 0.07 cm on average. Reviewed all 480 frames of Reply and listened to 72 frames of Dialogue.
- [x] Standard folded and settled after the gust at 2.2 s. A separate Mac check covered folds with `apart`. Shallows showed spray and bending reeds. The first key impact decoded within 0.1 ms of plan. Beacon broke with 12 impacts on Mac OpenGL.
- [x] Compared multi-view outlines, facial marks, carried objects, close texture, raised arms and coats through turns and wind. Across 46 views mean outline error fell from 0.87 to 0.76 cm and face marks from 0.24 to 0.21 cm.
- [x] Single-picture figures matched their outlines by 96%. Reviewed six reconstructed places. Compared FBX axes and units, rigged glTF and OBJ, STL and PLY imports.
- [x] With `wrinkles`, resting faces of Sofia, Mei, Rafael, Amara and the traveler matched those without to the byte, with `ASHEN_SKIN_LIGHT` and without. Checked a smile, raised and drawn brows and half-shut lids in up to four lights, and a film of Rafael with light under the skin. Folds keep their depth and color under it.
- [x] Reopened exported GLBs including a mid-walk pose. Checked ranges, alignment, weights and joints. USDZ samples passed `usdchecker --arkit`.

### Linux figures, geometry and models

- [x] On llvmpipe Citadel reached its sheet in 38 s. A Standard view from the source camera differed by 6.4 levels out of 255 on average.
- [x] On an RTX 4090 reviewed moving sculptures and a 60-frame walk and wave. Bending matched the reference within 2 µm. Twelve other scenes matched in Standard, Film and High.
- [x] On an MX330 Standard drew in Film and High. Checked strand contacts and a pinned 10 ms recording at 5 ms, including interpolation and endpoint handling.
- [x] Compared packing 80,000 boxes, nonuniform normals, mixed shadows, triangle and panel swarms and bounded temporary storage. The panel and triangle comparisons matched on NVIDIA, Intel and Mesa.
- [x] Warp on MX330 reused frozen meshes across 24 matching pairs. Checked changing roughness and emission on static geometry and animated colour across 19,200 boxes.
- [x] Two OBJ colours survived import. A rigged glTF panel shifted 42 pixels. Small GLB, ASCII FBX, STL and PLY samples drew.
- [x] Fifteen glTF tree instances under an animated parent matched ordinary nodes in all 24 comparisons on both MX330 and Mesa. Both optional and required extensions worked.
- [x] Tested blend opacity, overlapping paint, cutouts and unlit colour. Six glTF and six GLB opacity pairs matched their material equivalents.
- [x] Checked all 12 filter pairs, nine wrap combinations, texture rotation, sampler reuse and changing draw order. All 72 older model renders kept their images.
- [x] Independent transforms matched baked UVs within one level on moving panels. Separate UV sets and occlusion coordinates worked. All 24 occlusion sampler comparisons matched.
- [x] Compared 576 tinted materials, a 1,024-panel palette and 24 panels with shared maps. Opening 96 large PNGs reduced peak memory from 2,069 to 1,393 MiB. Older duplicate-map saves kept their images.
- [x] Compared a 32-clip import and 65,536-vertex sheets with single and blended weights. Skin positions and normals matched. Repeated poses shared deformation across 512 copies.
- [x] Tinting a four-map panel over seven frames reduced uploads from 28 to four. Checked packed opaque shadows with cutouts, mixed casters, 16,000 textured copies and interrupted uploads. UV data survived a retry and was released after success.
- [x] Matching adjacent trees used one painted draw for 2,048 copies. All 108 MASK and BLEND pairs matched. Reusing placement kept 96 pairs identical.

### Linux light and frame buffers

- [x] Moving a post before a clear sphere cut stray red pixels from 4,836 to zero in High. Glass behind opaque stripes changed zero pixels at 1×, 2× and 4×.
- [x] Inside a slab, a longer exit path reduced red from 197 to 96. Checked critical angles, frame edges, thickness and scaling. Clear panes stopped taking diffuse side light.
- [x] A ray leaving a box gave zero false crossings in 128 offsets. Narrow-gap second-wall hits rose from 83 to 128. All 54 bare-floor Film comparisons matched.
- [x] Rejected floor self-reflection and false bounce while keeping seven emitters. Checked flat-floor occlusion, scaled contacts, close reflections and glass at different scales.
- [x] Compared distant camera, planar mirrors, screen lighting, bulb and sun shadows. Three spotlight scenes shifted 262,144 m per axis stayed within one level. Checked telephoto beams, distant tubes and close dust.
- [x] Refit sun shadows during camera motion and zoom. Cached shadows matched fresh draws over 42 frames. Checked moving swarms, map growth, shadow exclusions and changing sun.
- [x] Compared spotlight projection, lamp range, empty faces, culling, near shadows and atlas size. Checked low bulbs, untextured batches and 120 posts with alternating shadow flags.
- [x] Checked steady keys, soft shadows, brightness swaps and switched-off lamps. Against a dense air reference tube error fell from 8.79 to 1.62. Compared a sweeping spotlight with stationary samples.
- [x] Checked the sun disk at zero power, metal in darkness and glass mirrored in water. Compared sky occlusion, reflection panoramas and sky-only frames. Named and automatic focus followed the scene.
- [x] Sharing a 4K lighting texture saved 64 MiB. Screen filter comparisons matched across 12 stills and 24 moves. Checked buffer reuse through opaque, dusty and glass frames.
- [x] Checked built-in and custom RGB readback, actual sample counts, Film buffers, odd-size bloom, frosted edges and thin foreground posts. Opaque controls matched on NVIDIA and Mesa.
- [x] Compared Python surface hooks and built-in air with a tint. All four air frames matched. Live dissolves matched independent references on MX330 and Iris Xe.

### Sound, films and tools

- [x] On Mac without FFmpeg checked scoring, impacts, Python audio, clips and replacement. Speech timing stayed within 6 ms. On Linux eSpeak NG raised levels in all three phrase windows.
- [x] The Lightkeeper joined four shots into 18.3 seconds at 1080p60 with sound. Checked HEVC, ProRes, HDR, portrait, movies as shots, stop and reuse.
- [x] Decoded 120 distinct 4K frames in one second with stereo. Checked Bridge frames 0, 572 and 959 at 120 fps. Both Daybreak AAC tracks began the chime at 0.500125 s.
- [x] Linux crossfades kept 24 decoded frames and times across H.264, HEVC and ProRes. Compared a 72,000-frame index, fixed timelines, portrait clips and repeated and backward reads.
- [x] Variable-rate Glass playback matched all 288 image requests and 330 panel reads. Review timing error fell from 0.881 s to zero.
- [x] Checked Matroska cuts, HEVC setting changes, delayed video, stream order, variable rates and different clocks. Interrupted streams and short exports failed before publication.
- [x] Checked spaced titles, explicit direction, mixed scripts, clusters, digits and raised letters. All 59 control masks matched. The animated digits preview changed one channel level at one pixel.
- [x] Watch found two jumps, black frames, a standstill and a late hit. Compared 24 faulty scenes to their warnings. Checked a tint-only revision and reverse-angle inspection through MCP.
- [x] Repeated Daybreak frames matched. Compared 47 GPU frames and 240 moving ray poses. Concurrent renders shared the device. On M5 Max a 240-frame film matched exactly with helpers and took 4.6 s versus 19.9 s alone. Checked interruption and lost helpers.
- [x] Depth, things and lines beside films of glass, a town with a crowd, a sculpture, a car, trees and smoke. The pixels given to the encoder matched with passes on and off, the files matched with and without helpers, and names matched `agent point`.

[Linux credits](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#who-made-it) · nirzaf brought Linux and CUDA rendering, models, lettering, cloth, places and speech. qxp1X corrected movie colour and X11 support. ptyll brought sculpting to Linux and fixed stroke colour across platforms.
