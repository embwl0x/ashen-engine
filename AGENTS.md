# Ashen on Apple Silicon

This is [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine). Use [FEATURES.md](FEATURES.md) to find the right tools for an idea. Use `./run.sh agent capabilities` to check which rendering options work on this Mac.

## First conversation

1. **Setup request** — follow [Mac setup](ONBOARDING.md) through step 3. Verify one preview and its Metal receipt. Report the checkout path, GPU and any relevant limits. Show the still or link it locally.
2. **No idea yet** — stop after the still and ask “What would you like to see?” Leave the example films for users who request them.
3. **Idea supplied now or later** — reuse the working checkout. Go straight to the brief below. Make reasonable creative choices for unspecified details. Ask only when a missing decision blocks the shot.

A hosted agent without Mac access can write a scene and provide the exact launch command. Claim a render only when you have its output.

## Start here

- **New Mac or missing tools** — follow [ONBOARDING.md](ONBOARDING.md). It covers native ARM64, developer tools, uv, clone, setup and a first draw. The Mac checkout already contains both original kits. Keep `Ashen Core/` and `Ashen Bridge/` intact.
- **Existing checkout** — work from the root. Use `./run.sh agent capabilities` for device support and `./run.sh agent guide` for a small scene. Request `agent schema` only when field details are needed.
- **Connected MCP client** — call `ashen_capabilities` with `{}`, then `ashen_preview` with `{"scene":"start"}` or the user's scene. [Tool reference](STUDIO.md#connecting-an-mcp-client). MCP accepts scene data. Trusted Python runs through the local shell.
- **Windows** — use [WINDOWS.md](WINDOWS.md) and the [Windows assistant guide](docs/windows-onboarding.md).

## Turn a brief into a film

Use the requested subject, motion, framing, duration, sound and delivery format. For a shareable film with no format specified, use 1080p60 H.264 MP4. Choose the shortest route that fits.

| Need | Route |
| --- | --- |
| Editable scene or small change | `./run.sh agent preview start --patch '{"materials":{"gold":{"color":"#008ACC"}}}'`. Pass the returned revision as the next scene. [JSON and tracks](STUDIO.md#data-edits-and-agent-tools) |
| Original meshes, shaders or music | Write a trusted Python file in a fresh work folder. Use `./run.sh shot FILE.py board`, then `./run.sh shot FILE.py render --size 4k --fps 60` for 4K60. [Short example](STUDIO.md#python-shots) · [Complete film](examples/observatory.py) |
| Original Bridge flight | `./run.sh photo` for the arch and `./run.sh full --fps 60` for the movie. [Bridge guide](MAC.md#bridge) |

For an example with ray tracing, use the following commands on a compatible Mac.

```sh
./run.sh agent board halo --quality quick
./run.sh agent preview halo --quality cinema --size hd --at 1.5
./run.sh agent render halo --quality cinema --dry-run
./run.sh agent render halo --quality cinema
```

## Check and deliver

1. Open the preview or board. Inspect the subject, camera path and last frame. For a moving property, edit its track. A track overrides the static value.
2. Repeat quality and output flags on each call. `cinema` uses MetalFX and HDR. Use `master` for native resolution, `--codec h264` for SDR, or the standard renderer for broad compatibility. [Presets](STUDIO.md#choosing-render-quality)
3. Check exit status or MCP `isError`. Use `path` and `message` to repair the failing field. Preserve earlier takes. For JSON edits, keep the revision ID. For Python, keep the script and its dependencies.
4. Return the actual movie, duration, dimensions, playback rate and audio status. Use the receipt to distinguish internal and output resolution. If a file is only on the Mac, say so. Keep takes local unless the user asks to share them.
