"""Native Metal renderer with the original Ashen Core 0.1.0rc6 scene API.

Adapted from Ashen Core, copyright 2026 Nick, Apache-2.0.
"""
from pathlib import Path

# Share the verified scene, geometry, output and example modules in place.
__path__.append(str(Path(__file__).resolve().parents[2] / "Ashen Core/src/ashen_core"))

from .scene import Camera, Material, Mesh, Scene, Sun
from .geometry import box, cylinder, lathe, prism, ring, triangles
from .output import render_sequence, save_png
from .renderer import Renderer

__all__ = [
    "Camera", "Material", "Mesh", "Scene", "Sun", "Renderer",
    "box", "cylinder", "lathe", "prism", "ring", "triangles",
    "render_sequence", "save_png",
]
