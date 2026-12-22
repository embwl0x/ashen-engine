# Read a shot in six changes

These are reduced views of real renders. Find your own full-size PNGs in **Gallery.html** beside your editable **shot.py**. Refresh the page after each take. The gallery runs locally, lists file locations and keeps the saved scripts with their pictures. Click any image to open the file.

## 1 · Lower the camera

| At the steps | 1.65 m lower |
|:--|:--|
| ![Original](pictures/original.jpg) | ![Lower eye](pictures/lower.jpg) |

Watch the green caps climb into the foreground. The eye moves down while the aim stays fixed. The visible strip of ground on the terrace narrows.

**Try saying** “Lower the camera until I can see the underside of the arch.”

| Beside the east arcade | Looking up through the same arch |
|:--|:--|
| ![High bay](pictures/arch-high.jpg) | ![Wedge stones overhead](pictures/arch-low.jpg) |

Use the `arch-high` and `arch-low` pair in the study run below. First move beside the arcade. Now change just the eye height from 5.2 to 2.72 m. Look for the curved band of stone above the globe.

## 2 · Tighten the lens

| Lower view | Narrower field of view |
|:--|:--|
| ![Wide](pictures/lower.jpg) | ![Tight](pictures/lens.jpg) |

Change `LENS` from `1.0` to `0.74` in the working `shot.py` and make a new take. Compare the two `lower.png` files. The globe fills more of the picture and the edges fall away. The camera stays put.

## 3 · Move the sun

| Light from the left | Light from the right |
|:--|:--|
| ![West](pictures/sun-west.jpg) | ![East](pictures/sun-east.jpg) |

Find the bright arcade and the shadow across the plinth. The `sun-west` and `sun-east` studies flip only the first number in the direction towards the sun.

**Try saying** “Turn sunset into early morning.”

| Warm evening | Cooler morning |
|:--|:--|
| ![Evening](pictures/lapis.jpg) | ![Morning](pictures/morning.jpg) |

Change `HOUR` from `"sunset"` to `"morning"` with a lapis rim. This portrait preset moves the sun **and** changes its colour, strength, sky and fill light. World time stays at 2.5 seconds.

## 4 · Add an object

| Original instrument in the new framing | An extra ring |
|:--|:--|
| ![Teeth exposed](pictures/bare.jpg) | ![Copper hoop](pictures/copper.jpg) |

See the gap between the teeth and the copper? In `portrait()` a new circular tube stands upright around the globe. The `bare` study passes `None` for the rim. The `copper` study adds the mesh. The original and lower cameras still see the unmodified world.

## 5 · Choose a material

**Try saying** “Change only the outer ring to lapis blue.”

| Copper | Lapis blue |
|:--|:--|
| ![Copper](pictures/copper.jpg) | ![Lapis](pictures/lapis.jpg) |

Use the **portrait** in `shot.py`. Change `RIM` from `"#df6a3a"` to `"#214acb"`. Only the surface colour changes. The gloss and metallic response stay fixed. To soften a highlight in a separate experiment, raise the rim material’s `roughness` from `.22` to `.65`.

## 6 · Bring the camera home

| Frame 0 | Frame 119 |
|:--|:--|
| ![Over the channel](pictures/approach.jpg) | ![On the globe](pictures/arrival.jpg) |

In `moving()` the camera crosses the steps, then slows as the towers line up. The ripples keep moving. Use the gallery slider to check where the steps leave the frame.

## For the assistant

Run these from the **working folder** in PowerShell. Use a new name each time and check the result before carrying on.

```powershell
$py = (Resolve-Path ".\env\Scripts\python.exe").Path
& $py -I -B .\shot.py "Picture studies" --studies
& $py -I -B .\shot.py "Lens test"
```

The studies have fixed settings. For Lens test, edit `LENS` as above first. Each ordinary take saves the original, lower and portrait views and six small frames of the original Meridian move. Only `--film` makes the full portrait move. The gallery compares matching pictures with the previous completed take of that type. A saved script inside a take is a record. To revisit it, preserve your latest edits and copy the chosen script back to the **top** of the work folder. Keep `gallery.py` and `watch.py` beside it.

### A sequence is a film in pictures

A PNG holds one lossless frame. Play them in number order. The small test starts at frame **000030** at 12 frames per second, so its first picture is at 30 ÷ 12 = 2.5 seconds. Its six frames represent half a second and appear as the Original camera test strip. The full film starts at **000000** and ends at **000119**. At 24 frames per second that gives five seconds. The gallery is a preview. For precise timing import the first frame into your editor as an **image sequence** at 24 fps.

Keep both numbered sequences. For a requested export use an existing trusted FFmpeg with libx264. Set `$encoder` to its verified absolute path. In the work folder choose **Low film** for the lower approach or set `$take` to **First film** for the higher approach. Check each command before continuing.

~~~powershell
$take = "Low film"
& $encoder -n -framerate 24 -start_number 0 -i "$take\motion\frame_%06d.png" -frames:v 120 -an -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart "$take.mp4"
& $encoder -v error -xerror -i "$take.mp4" -f null -
~~~

Check all 120 frames decode at 1280 × 720, 24 fps, five seconds. Play it through and compare the opening, middle and end to the numbered originals. Keep the gallery if no encoder is available. The gallery uses Pillow to make a local WebM viewing copy. There is no bundled MP4 encoder. Never install one automatically.

## Your own world · Tide Harp

| First view | Around the plinth |
|:--|:--|
| ![Red vanes](pictures/harp.jpg) | ![The reeds open](pictures/orbit.jpg) |

Make a fresh scene from simple shapes. In **scene.py**, `build(t)` starts empty. Add the pool first, then a base and one upright vane. Repeat the vane along a curve. Finally turn the vanes over time and move the eye around them. The numbered blocks show each step. This example uses no Meridian geometry.

```powershell
& $py -I -B .\scene.py "Tide Harp"
& $py -I -B .\scene.py "Harp move" --film
```

The second command adds 96 frames at 24 fps. Try nine vanes by setting `REEDS = 9` and make another still under a new name. Check the gaps against your first view. Replace the sculpture block with your own shapes using the [scene reference](API.md). Keep the camera, pool and lighting as a starting point.
