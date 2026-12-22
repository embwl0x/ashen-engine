# Through the arch · Ashen Bridge 0.1.0rc6

Fly across the bridge, under the arch and into a city on fire. The film lasts eight seconds. Let your assistant handle setup and explain each wait. You decide what to change after watching.

> Read AGENTS.md and BRIDGE.md here. Help me make the original full flight. Check with me before setup and before the whole film. Show it on its own. Keep every take and wait for me to direct changes.

**Tomorrow** open the saved full-size WebM in Chrome or Edge. Keep the whole project, including the original pictures and each take’s settings.json. Tell your assistant which take to continue from. You can keep directing.

## Local assistant · before setup

Read AGENTS.md here and the matching Core TESTING.md for trust, recovery, installation and consent. For an existing working project verify its install.json, package-checks.json, kit pins, chosen receipt, device, files and settings and resume only missing steps. Never reinstall over it. Preserve [terms](NOTICES.md) and [film credits](WHAT_CAN_I_DO.md).

Use the exact Ashen-Core-0.1.0rc6.zip and Ashen-Bridge-0.1.0rc6.zip. Verify both independently before extraction. Keep Ashen Core with first_shot.py and SOURCE.sha256 beside Ashen Bridge with start.py and KIT.sha256. The launcher recognises one extra Explorer folder per ZIP. If renamed, use --core with the exact verified Core path. Stop on ambiguity. Start in their parent with 5 GB free. Use trusted Windows x64 CPython 3.14.10 or later in the 3.14 line. Set $python to its verified full path.

Ask for Python recovery separately if needed. With missing packages, “May I download nine checked files from PyPI, including SciPy, about 61 MB, into the new My Bridge folder? We can use verified local files instead or stop.” Explain pypi.org and files.pythonhosted.org, temporary work under setup and the new isolated env. For an approved local set use only the nine matching wheels, including SciPy 1.18.1, in $wheels. Ask before installing even from cache. Only with download approval replace --wheels $wheels with --download. For manual staging see TESTING.md. No implicit fetch or elevation.

Explain that setup tests graphics, makes an internal diagnostic and will be followed by full-size checks. Ask before using graphics. Even --prepare-only runs the doctor. No supported CPU-only route. A built-in chip may work. Check actual GL_RENDERER and version in install.json against each take. If different or unconfirmed, stop and explain before continuing. The --rtx check requires an already active RTX 3060 Laptop GPU. It cannot select a device. Do not change preferences or promise sharper pictures on a faster card.

## First picture and film

Use PowerShell one line at a time. Check exits. Use fresh names. In the work folder set $py again after reopening a terminal.

~~~powershell
& $python -I -B ".\Ashen Bridge\start.py" "My Bridge" --wheels $wheels
Set-Location -LiteralPath ".\My Bridge"
$py = (Resolve-Path -LiteralPath ".\env\Scripts\python.exe").Path
~~~

Check versions and install.json with 12 renderer, five launcher and three ordered tests. Check the automatic technical still internally. Never display or link small checks or six-fps previews as the first experience. Never upscale. With permission for full-size checks run

~~~powershell
& $py -I -B .\Bridge\bridge.py gate "Landmarks"
~~~

Check the unedited opening F000, arch F143 and arrival F239. A single original photo at F143 is an alternative. First show **one verified original 1920 × 1080 picture with eight samples**. Name the device plainly. Check space. Use comparable local timing only and separate conversion. A still cannot predict the whole job. If full quality fails, describe the specific issue and offer troubleshooting or a pause. Ask before the full silent eight-second film. Keep every PNG. Only after agreement run

~~~powershell
& $py -I -B .\Bridge\bridge.py full "Original flight"
~~~

**Verify before showing.** Require zero exit, no Incomplete.html, intact kit, manifest and pins, matching receipt.json and settings.json, correct mode, device, exact PNGs and sample counts, all 17 expected resources and zero denials on every take. For full flights check 240 distinct decoded 1920 × 1080 pictures F000–F239 at 30 fps, eight samples each. Original has no edit. Inspect paving, fire, arch clearance, motion and finish. The internal still is a single 640 × 360 F143 with one sample. Keep diagnostics private.

After checks create a native silent single-film WebM with the included viewing helper.

~~~powershell
& $py -I -B .\Bridge\compare.py --solo "Original flight"
~~~

Verify the printed file, dimensions, duration and actual playback where possible. Disclose anything untested. Lead with **Play my film** linked directly to that file. Wait for the visitor to watch. Keep the original PNGs. View.html steps through originals and may skip. Comparison pages reduce each view to 960 × 540. Save those for later. Optional H.264 MP4 requires separate consent and an existing trusted encoder. Use Core PICTURES.md with F%03d.png starting at 0, 240 frames at 30 fps, no audio, a new destination and a full decode and playback check.

## Each requested change

Copy the chosen take’s settings.json under a fresh name beside Bridge/bridge.py. Never edit saved settings or supplied presets. Change only the request. Use all four keys. Camera drop lower_metres is 0–3 m. Sun direction sun_xyz has three numbers from −1 to 1 with z above 0.05. Stone tint stone_rgb has three values from 0 to 2. Boolean slate_blocks changes masonry. Lower.json already lowers the camera 2.35 m. To warm stone after a drop keep the drop. Omit --edit only for a reset. Rain needs a separate agreed test with the same camera.

For example, if the requested edit is saved as MyChange.json, confirm a matching full-quality arch picture first. After agreement render the new take, repeat all checks and make its solo file.

~~~powershell
& $py -I -B .\Bridge\bridge.py photo "Change picture" --edit MyChange.json
& $py -I -B .\Bridge\bridge.py full "Changed flight" --edit MyChange.json
& $py -I -B .\Bridge\compare.py --solo "Changed flight"
~~~

Compare matching pictures, controls and both solo links. Only for a validated zero-to-positive camera drop with identical other settings, device, kit, rate and range use compare.py with the two actual full take names and a fresh page, for example `& $py -I -B .\Bridge\compare.py "Original flight" "Lower flight" Flights.html`. Invite another change and keep every version.

**If something fails** keep the take, private logs and notice. A saved PNG after a failed audit is incomplete. Never show, compare or count it. Explain and ask before ordinary-user diagnostics or a context change. A Windows version lookup can time out, but a denial alone does not identify its caller. Never disable the audit or elevate. After resolving the cause, seek permission to retry the same step under a new name. For a failed setup use a new project. Use only a successful name thereafter. If just the viewing copy failed, preserve valid originals and repeat only the conversion. Stop unresolved work and explain what’s safe.
