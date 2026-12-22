# Ashen improvement checklist

For an engine improvement pass, start with the first open item in scope. Use the shot beside it to expose the problem. Inspect the actual render and record what changed, how it was checked and what still needs work. Keep reusable source scenes. Delete temporary media and review revisions created for the check. A checkmark covers only the behavior described beside it.

## Verified in the Mac engine

- [x] **120 fps delivery.** Decoded a one-second 3840 × 2160 Film export with 120 distinct H.264 frames, evenly spaced timestamps and one second of stereo audio. The M5 Max took 13.7 seconds for the moving lake camera with four subframes. Checked Bridge frames 0, 572 and 959 at 120 fps.
- [x] **Footing and weight transfer.** Compared a planted sole at 0.16 and 0.33 seconds of a walk and reviewed an 86-frame run at 60 fps. Check heel roll, toe-off and the airborne interval when changing gait.
- [x] **Body controls.** Reviewed three builds with different proportions. Waist, shoulder width, hip width, muscle and leg length adjust the same rig.
- [x] **Expression and grip.** Reviewed eyelids, cheek motion during a smile and hand curling. The portrait and hands are still stylized.
- [x] **Directed movement.** In `arrival`, walk 1.5 m, stop, turn 90°, sit on a 45 cm bench, pause and stand. The route finishes at 6.3 s. Reviewed frames from the 390-frame 640×360 export at 60 fps.
- [x] **Stairs and ramps.** Reviewed two steps up and down and a 12° uphill walk from the side. The planted heel, sole and toe stayed fixed between 0.65 and 1.10 s on the first 16 cm step. Corrected a patch of scalp visible in profile.
- [x] **Contact sounds.** Compared the encoded audio of `arrival` with its eight planned footfalls. Each onset was within 1 ms of the cue and there were no extra steps while seated.
- [x] **Hand direction.** Reviewed six close-up poses with `hero.left_hand`. The index finger stays extended as the other fingers curl, then the palm turns and opens. Smoothed the wrist and checked all five fingertip coordinates.

- [x] **Grasp and release.** Reviewed the mug pickup and two-hand carrier on Metal. Each 72-frame movie had 37 full-hold samples per active hand and zero missed anchors. Also inspected a rotated mug and an out-of-reach placement. Corrected the little finger crossing the handle. Finger contact remains an approximation.
- [x] **Seated posture and reach.** Compared three builds from front, profile and three-quarter views. Adjusted shoulder motion, folds at bent elbows and knees, seated hip volume, jacket clearance and hands resting on thighs. Checked the transition in `arrival`. Loose cloth and body collision are still open.

## People and physical interaction

- [ ] **Balance and uneven terrain.** Walk across irregular ground with a load, take a push and recover. Check center of mass, contact loss and foot sliding, including when changing speed or direction.
- [ ] **Portrait realism.** Check eye corners, tear line, skin texture, lip edges, hair roots and catchlights under soft side light and hard backlight. Vary facial structure across characters.
- [ ] **Speech and expression.** Speak a line, pause and smile. Check jaw, teeth, tongue, asymmetric expression and the timing of lip closures.
- [ ] **Hair and cloth.** Turn sharply in a coat. Check strand groups, lag, folds, settling and self-contact.
- [ ] **Solid objects.** Drop a heavy key onto wood. Check mass, friction, bounce, collision, stable rest and impact timing.

## Picture and world

- [ ] **Environment.** Step into shallow water. Check ripples, spray and wet surfaces at the right scale. Check wind direction across hair, dust, smoke and vegetation.
- [ ] **Materials.** Rotate a glass bottle with a brushed metal cap against a window. Check thickness, transmission and small surface details.
- [ ] **Light.** Move an area light across a face and polished surface. Check contact shadows, bounced light and reflection stability.
- [ ] **Camera.** Track a subject from wide to close. Check focus pulls, lens response, shutter blur, easing and motion at cut boundaries.
- [ ] **Fine detail in motion.** Pan past the Cinema rings, wires, stars and clouds. Inspect the full-resolution master and compressed copy for stair-stepping, shimmer, texture aliasing and highlight flicker.
- [ ] **Color and delivery.** Cut from a dark room to bright sky at 4K60. Check gradients, highlight roll-off, compression and audio sync. Compare SDR and HDR when both paths are available.

## Sound, editing and agent workflow

- [ ] **Sound.** Walk from stone to carpet under dialogue and music. Match the footfalls to each material, room response and mix level.
- [ ] **Continuity.** Cut between a wide and reverse angle. Reuse character identity, prop placement and motion timing. Revise just one shot.
- [ ] **Speed.** Compare render receipts for the same shot and settings. Reduce repeated pose work and memory transfers while preserving motion samples.
- [ ] **Agent experience.** Start with the Mac package and a sentence. Discover controls, render, recover from a bad value and change one detail using the CLI or one JSON request. Keep the same controls discoverable through MCP.

See [Features](FEATURES.md) for available capabilities and [Characters](CHARACTERS.md) for placement and rig limits.
