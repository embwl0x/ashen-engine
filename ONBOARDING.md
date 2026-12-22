# Set up Ashen on an Apple Silicon Mac

[Agent quick reference](AGENTS.md) · [Shot and MCP guide](STUDIO.md) · [Windows setup](WINDOWS.md) · [Windows assistant guide](docs/windows-onboarding.md)

This is the Mac fork. It includes the original Core and Bridge sources and artwork. Use the current `main` branch for Cinema and the agent tools. The older release ZIPs are snapshots of earlier versions.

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

Install only missing prerequisites within the user's permissions.

| Missing tool | How to proceed |
| --- | --- |
| Apple developer tools or Git | Run `xcode-select --install` and let the user complete the [Apple installer](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools). Check `xcrun --find clang++` again when it finishes. A working Xcode installation also qualifies. |
| uv | If Homebrew is already available, run `brew install uv`. Otherwise use the [official uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/). The launcher also searches `$HOME/.local/bin` and `/opt/homebrew/bin`. |
| FFmpeg | Optional for shots with a Python score. With Homebrew, use `brew install ffmpeg`. Check `command -v ffmpeg` in the shell running the shot. Silent MP4, ProRes and HDR exports use Apple frameworks. |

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

Use a writable folder the user has chosen. For a new checkout, run

```sh
git clone https://github.com/embwl0x/ashen-engine.git
cd ashen-engine
```

If the repository is already present, work in that checkout. Check `git status -sb` and `git remote -v` first. Keep existing takes and edits. The remote for this fork may have a name other than `origin`. If the current checkout lacks `mac/studio/quality.py`, check the branch and repository URL before updating. A separate fresh checkout is an option when local changes must stay isolated.

A [current source ZIP](https://github.com/embwl0x/ashen-engine/archive/refs/heads/main.zip) also works. Extract it first. If the executable bit is missing, use `bash run.sh` for CLI commands. For direct MCP launch, restore it with `chmod +x run.sh`.

## 3. Build locally and verify Metal

From the checkout root, run each command in order. Stop on a nonzero exit and address the reported error.

```sh
./run.sh setup
./run.sh agent capabilities
./run.sh agent preview start
```

The initial setup needs internet access. The [launcher](run.sh) uses uv to provision ARM64 CPython 3.14.11 and install the [pinned packages](mac-arm64.lock). It builds the native library in `.build/`. Python and its environment live in `.python/` and `.venv-metal/`. Keep the checkout in place. Subsequent renders can run offline.

The capability report names the device and suggests render settings. The preview is the first actual draw. Read its JSON, open the PNG at `file` and check the JSON at `receipt`. Expect a gold sphere above water, `device.backend` equal to `Metal` and the Mac's GPU in `device.name`. If you already have a scene, preview it instead. The terminal prints paths on the rendering Mac.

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
| Create a scene from a brief or add sound | [Python shots](STUDIO.md#python-shots) |
| Revise an object or animate the camera | [JSON scenes](STUDIO.md#data-edits-and-agent-tools) |
| Connect a local agent | [MCP setup](STUDIO.md#connecting-an-mcp-client) |
| Reproduce the original city flight | [Bridge commands](MAC.md#bridge) |
| Resolve a setup, quality or export error | [Troubleshooting](MAC.md#troubleshooting) |
