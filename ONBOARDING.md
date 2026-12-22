# Set up Ashen on an Apple Silicon Mac

[Agent quick reference](AGENTS.md) · [Shot and MCP guide](STUDIO.md) · [Windows setup](WINDOWS.md) · [Windows assistant guide](docs/windows-onboarding.md)

This Mac fork includes Core, Bridge and the original artwork. Use the current `main` branch for the latest features. Older release ZIPs are snapshots.

**Returning to a working Mac?** Open the existing checkout. Run `./run.sh agent capabilities` there and continue with [the brief](AGENTS.md#turn-a-brief-into-a-film). If the user asked to verify setup, [check a preview](#3-build-locally-and-verify-metal) first.

## 1. Find the Mac and check the tools

Run these checks on the Mac that will render the film. A remote Linux workspace can prepare a scene, but it cannot run the Apple GPU backend. A chat agent needs local shell access for setup. An already connected MCP client can go straight to [the tool calls](STUDIO.md#connecting-an-mcp-client).

```sh
uname -sm
xcode-select -p
xcrun --find clang++
command -v git
command -v uv
```

Expect `Darwin arm64` and paths to the tools. If you see `Darwin x86_64`, check `sysctl -in sysctl.proc_translated`. A result of `1` means the process is running under Rosetta. Reopen a native terminal on that Mac. Intel Macs are unsupported.

Install only missing prerequisites within the user's permissions. If the shell cannot find an existing uv installation, check `$HOME/.local/bin` and `/opt/homebrew/bin` first.

| Missing tool | How to proceed |
| --- | --- |
| Apple developer tools or Git | Run `xcode-select --install` and let the user complete the [Apple installer](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools). Check `xcrun --find clang++` again when it finishes. A working Xcode installation also qualifies. |
| uv | If Homebrew is available, run `brew install uv`. Otherwise follow the standalone steps below. |
| FFmpeg | Required for movies with audio or imported recordings. Existing movies also need ffprobe. Check `sound` in `./run.sh agent capabilities`. Homebrew users can install both with `brew install ffmpeg`. Silent movies and synthesized WAVs work without it. |

If uv is missing and Homebrew is unavailable, use the [versioned standalone installer](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer). Download it into a fresh temporary folder and inspect it before execution.

```sh
uv_dir="$(mktemp -d)"
curl -fsSL https://astral.sh/uv/0.14.0/install.sh -o "$uv_dir/install.sh"
```

After reviewing the installer and confirming the installation is within the user's request, run

```sh
sh "$uv_dir/install.sh"
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

Keep the same shell for these commands or use the actual path printed by the installer.

## 2. Get the fork

Reuse an existing checkout first. Check `git status -sb` and `git remote -v` there. Keep existing takes and edits. This fork's remote may have a name other than `origin`. If `mac/studio/quality.py` or `examples/person.json` is missing, check the branch and repository URL. A separate checkout can keep local changes isolated.

For a fresh installation, start in a writable project folder and run

```sh
git clone https://github.com/embwl0x/ashen-engine.git
cd ashen-engine
```

A [current source ZIP](https://github.com/embwl0x/ashen-engine/archive/refs/heads/main.zip) also works. Extract it first. If the executable bit is missing, use `bash run.sh` for CLI commands. For direct MCP launch, restore it with `chmod +x run.sh`.

## 3. Build locally and verify Metal

From the checkout root, run each command in order. Stop on a nonzero exit and address the reported error.

```sh
./run.sh setup
./run.sh agent capabilities
./run.sh agent preview start
```

The initial setup needs internet access. The [launcher](run.sh) uses uv to provision ARM64 CPython 3.14.11 and install the [pinned packages](mac-arm64.lock). It builds the native library in `.build/`. Python and its environment live in `.python/` and `.venv-metal/`. Keep the checkout in place. Subsequent renders can run offline.

The capability report names the GPU in `device` and suggests render settings. The preview is the first actual draw. Its final JSON gives paths on the Mac.

- Open the PNG at `file`. For `start`, expect a gold sphere above water.
- Open the JSON at `receipt`. Check that `device.backend` is `Metal` and `device.name` matches the GPU in the capability report.

### When setup is complete

Give the user the checkout path from `pwd -P`, the GPU name and the preview. Mention any feature limits that affect their request. If they asked only for setup, ask “What would you like to see?” and wait for their idea. Keep the checkout for future shots. The launcher reuses the local environment and compiled library when their inputs are unchanged.

If the preview failed, report the failing step and use [troubleshooting](MAC.md#troubleshooting) before calling the Mac ready.

## 4. Make the requested film

When the user gives you an idea, choose a technique from the [feature index](FEATURES.md) and follow the [shot workflow](AGENTS.md#turn-a-brief-into-a-film). If they already gave you a brief during setup, continue with it immediately.

For a requested demo, the three-second [Halo](examples/halo.json) camera move uses the default raster renderer and produces a silent 1080p60 MP4.

```sh
./run.sh agent board halo
./run.sh agent render halo --dry-run
./run.sh agent render halo
```

Inspect the six frames before the movie. The plan should show 180 frames at 60 fps. The final JSON points to the movie and its receipt. Check both, open the result if possible and return the file or an accessible link. For an HDR version, repeat `--quality cinema` on the board, plan and render if supported.

| Next task | Guide |
| --- | --- |
| Add music, sound effects or recordings | [Sound guide](SOUND.md) |
| Create a scene from a brief | [Python shots](STUDIO.md#python-shots) |
| Direct a character | [Character guide](CHARACTERS.md) · [Example scene](examples/person.json) |
| Render a 4K60 film | [4K60 workflow](STUDIO.md#a-4k60-shot) |
| Revise an object or animate the camera | [JSON scenes](STUDIO.md#data-edits-and-agent-tools) |
| Connect a local agent | [MCP setup](STUDIO.md#connecting-an-mcp-client) |
| Reproduce the original city flight | [Bridge commands](MAC.md#bridge) |
| Resolve a setup, quality or export error | [Troubleshooting](MAC.md#troubleshooting) |
