"""One set of image options for trusted shots, the JSON CLI and MCP."""
from ashen_core.renderer import capabilities
from .schema import Problem, choice, number

PRESETS = {
    "standard": dict(lighting="raster", scale="native", codec="h264"),
    "quick": dict(lighting="gi", gi_samples=2, scale="performance", samples=1, codec="h264"),
    "cinema": dict(lighting="gi", gi_samples=8, scale="quality", codec="hdr"),
    "master": dict(lighting="gi", gi_samples=24, scale="native", codec="hdr"),
}
CODECS = {"h264": "H.264 SDR MP4", "prores": "ProRes 422 SDR MOV",
          "hdr": "HEVC Main 10 PQ BT.2020 MP4"}
OPTIONS = {
    "quality": {**choice(*PRESETS), "description": "quick for drafts. cinema for reflections, diffuse GI, MetalFX and HDR movies. master for native resolution."},
    "lighting": {**choice("raster", "reflections", "gi"), "description": "gi includes reflections. Overrides quality."},
    "scale": {**choice("native", "quality", "performance"), "description": "Native or MetalFX spatial from 75% or 50% per axis."},
    "gi_samples": number(1, 64, "integer"),
    "exposure": {**number(-6, 6), "description": "Exposure in stops."},
    "samples": {"type": "integer", "enum": [1, 2, 4]},
    "dry_run": {"type": "boolean", "description": "Return resolved settings without creating a take."},
}


def feature_report():
    caps = capabilities()
    suggested = {"quality": "cinema"}
    if not caps["ray_tracing"]:
        suggested["lighting"] = "raster"
    if not caps["metalfx_spatial"]:
        suggested["scale"] = "native"
    if not caps["hevc_hardware_1080p"]:
        suggested["codec"] = "h264"
    return {**caps, "suggested_render": suggested, "presets": PRESETS, "codecs": CODECS,
            "note": "HEVC hardware probe uses 1080p. The writer checks the requested profile and dimensions at export."}


def resolve(args, action, size, w, h, frames, fps):
    quality = args.get("quality", "standard")
    preset = PRESETS[quality]
    lighting = args.get("lighting", preset["lighting"])
    scale = args.get("scale", preset["scale"])
    codec = args.get("codec", preset["codec"]) if action == "render" else None
    if "gi_samples" in args and lighting != "gi":
        raise Problem("gi_samples", "Choose lighting=gi or omit gi_samples")
    caps = capabilities()
    if not caps["device"]:
        raise Problem("device", "A Metal device is required")
    if lighting != "raster" and not caps["ray_tracing"]:
        raise Problem("lighting", "Metal ray tracing unavailable. Use lighting=raster and omit gi_samples")
    if scale != "native" and not caps["metalfx_spatial"]:
        raise Problem("scale", "MetalFX unavailable. Use scale=native")
    if codec == "hdr" and not caps["hevc_hardware_1080p"]:
        raise Problem("codec", "Hardware HEVC unavailable. Use codec=h264")
    factor = {"native":1, "quality":.75, "performance":.5}[scale]
    settings = dict(lighting=lighting, scale=scale, exposure=args.get("exposure", 0),
                    gi_samples=args.get("gi_samples", preset.get("gi_samples", 8)) if lighting == "gi" else 0,
                    samples=args.get("samples", preset.get("samples", 1 if size == "draft" else 4)))
    plan = dict(quality=quality, **settings, output=[w,h], internal=[round(w*factor),round(h*factor)],
                frames=frames, format=CODECS[codec] if codec else "SDR preview")
    if codec:
        plan.update(fps=fps, codec=codec)
    if not settings["gi_samples"]:
        del settings["gi_samples"]
    return plan, dict(**settings, hdr=codec == "hdr")
