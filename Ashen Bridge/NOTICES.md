# Ashen Bridge · 0.1.0rc6

Copyright 2026 Nick

Ashen Engine was created and directed by Nick, with AI-assisted development.

## Apache License, Version 2.0

The Apache License, Version 2.0 applies to Nick’s eligible original contributions to start.py, Bridge/bridge.py, Bridge/compare.py, Bridge/watch.py, the Reach Python scene and shader files, Original.json and Lower.json in Bridge, and the original words in these guides and notices. See the [complete licence](LICENSE.txt), [official text](https://www.apache.org/licenses/LICENSE-2.0.txt) and the NOTICE file. Supplied as is, without warranties or conditions except as the licence or law requires. No trade mark grant beyond the licence. This edition revises setup, viewing, guidance, notices and verification references. Viewing copies use the existing, separately installed Pillow dependency. No codec binary is included. The rendering logic is unchanged.

## Creative Commons Attribution 4.0 International

Seven textures from Ashen Reach, in `Bridge/reach/artwork/`. The renderer flips and filters these images and uses mipmaps. The files are supplied unchanged.

- ashlar.png — Limestone
- cliff.png — Layered rock
- facades.png — Four wall panels
- flagstones.png — Road and paving
- foliage.png — Alpha-tested crowns
- sky.png — Directional clouds
- slate.png — Roof tiles

These specified illustrations or textures are by Nick, Copyright 2026 Nick, from Ashen Bridge 0.1.0rc6. They are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [full legal text](CC-BY-4.0.txt), including section 5. Supplied as is, without warranty. When sharing, credit Nick, identify the source, retain supplied credits, copyright, licence and disclaimer references, link the licence and retain a supplied source link where reasonably practicable. Indicate changes and retain earlier change information. Respect reasonable removal requests under the licence. No endorsement, claim of exclusivity or further restriction on recipients’ licensed rights.

## USGS elevation data

Terrain credit — U.S. Geological Survey, 3D Elevation Program, USGS 1 Arc Second n44w111 20250122, published 23 January 2025. Keep the original `Bridge/reach/terrain/USGS_1_n44w111.tif` together with `USGS_1_n44w111.xml`. Read the full accompanying metadata including access, use, accuracy and liability provisions. Both are unchanged and outside the Ashen licences. See [USGS credits and data policy](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits) and [3DEP](https://www.usgs.gov/3d-elevation-program).

Ashen crops and resamples two sections, reorients and warps them, subtracts 1840 and 1950 metres, applies scales of 0.082 and 0.143 respectively, offsets and blends the slopes and shades gullies for a fictional valley. No guarantee of accuracy, current conditions, display or fitness. Unsuitable for navigation, surveying or critical decisions. USGS and the US Government accept no liability for improper use. No endorsement by USGS or the US Government is implied.

## Separately installed software

Bridge needs matching Core. SciPy is specific to Bridge. Use the two Core locks and Bridge/scipy.lock. Version lists, lock values, checksums and inventories identify files. They do not relicense upstream components.

- glcontext 3.1.0 — MIT. Native context binding.
- moderngl 5.13.0 — MIT. Requires glcontext >=3.
- numpy 2.5.4 — BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0. OpenBLAS, LAPACK, libgfortran, GCC runtime exception, SVML, MSVC runtime and subcomponent notices.
- packaging 26.4 — Apache-2.0 OR BSD-2-Clause. Alternative terms, retain both texts.
- pillow 13.0.0 — MIT-CMU. Imaging and codec notices including FreeType, JPEG, TIFF, WebP, zlib.
- pip 26.3.1 — MIT. Vendored packages including certifi, packaging and urllib3.
- scipy 1.18.1 — BSD-3-Clause + components. OpenBLAS, LAPACK, libgfortran, GCC runtime exception and bundled component terms.
- setuptools 84.2.1 — MIT. Vendored packages and NOTICE files.
- wheel 0.48.0 — MIT. Requires packaging >=24.

These wheels are installed separately. Retain their original licences, copyright, component and attribution notices including vendored libraries, codecs and compiler runtimes. See each wheel’s .dist-info and bundled notices. Review the full upstream conditions before redistributing dependencies. Python and its components retain their own terms. No interpreter, third-party wheel, encoder or driver is supplied.

[What can I do?](WHAT_CAN_I_DO.md) · Questions or reports to support@ashenengine.com. Omit personal details, credentials and private logs.
