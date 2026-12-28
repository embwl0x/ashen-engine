"""Trusted Python shots on Linux. Only the local CLI loads scripts.

Shots written for the Mac may carry Metal snippets in COMMON, SKY, MOVE,
MATERIAL, SURFACE and POST. They are translated to GLSL here: Metal vector and matrix types, saturate,
literal suffixes, in.field and image.read. A shot can instead supply GLSL_COMMON,
GLSL_SKY, GLSL_MOVE, GLSL_MATERIAL, GLSL_SURFACE or GLSL_POST, which are used as written on Linux.
"""
import importlib.util
from pathlib import Path
import re

_MAC = Path(__file__).resolve().parents[3] / "mac" / "studio" / "direct.py"
_spec = importlib.util.spec_from_file_location("studio.metal_direct", _MAC)
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
Stage, primitive, Placed, OWN = _metal.Stage, _metal.primitive, _metal.Placed, _metal.OWN
triangles = _metal.triangles

CORE = Path(__file__).resolve().parents[2] / "core.glsl"
HOOKS = ("COMMON", "SKY", "MOVE", "MATERIAL", "SURFACE", "POST")
TYPES = [(r"\b(?:float|half)([234])x([234])\b", lambda m: "mat" + (m[1] if m[1] == m[2] else m[1] + "x" + m[2])),
         (r"\b(?:float|half)([234])\b", r"vec\1"), (r"\bint([234])\b", r"ivec\1"),
         (r"\buint([234])\b", r"uvec\1"), (r"\bbool([234])\b", r"bvec\1"), (r"\bhalf\b", "float"),
         (r"\bconstexpr\s+(?:constant\s+)?", "const "),
         (r"\b(?:inline|SHARED|constant|thread|device)\s+", ""), (r"\bmetal::", ""), (r"\batan2\(", "atan("),
         (r"(?<![\w.])in\.", "fragIn."), (r"\bimage\.read\(", "imageRead("),
         (r"\bimage\.get_width\(\)", "uint(textureSize(coreImage, 0).x)"),
         (r"\bimage\.get_height\(\)", "uint(textureSize(coreImage, 0).y)"),
         # GLSL has no scalar-to-vector initialisation such as `float3 bloom = 0;`.
         (r"\b((?:[iub]?vec|mat)[234])\s+(\w+)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[fh]?)\s*;",
          r"\1 \2 = \1(\3);"),
         # GLSL 4.10 spells `int a[2] = {1, 2};` as a constructor.
         (r"\b(\w+)\s+(\w+)\s*\[(\d+)\]\s*=\s*\{([^{}]*)\}", r"\1 \2[\3] = \1[\3](\4)"),
         # A struct is made with braces in Metal and with a call in GLSL.
         (r"\breturn\s+([A-Z]\w*)\{([^{}]*)\};", r"return \1(\2);"),
         # GLSL float literals accept f but not h.
         (r"(\d(?:\.\d*)?|\.\d+)h\b", r"\1")]


def _without_view(text):
    """The helpers of core.glsl read the view themselves. A shot can call something of its own `view`, so only their calls lose it."""
    for call in reversed(list(re.finditer(r"\b(?:onScreen|coreAround|coreEmitter|coreDaylight|coreDaySky|coreAerial)\s*\(", text))):
        depth = 1
        for part in re.finditer(r"[()]", text[call.end():]):
            depth += 1 if part[0] == "(" else -1
            if not depth:
                end = call.end() + part.start()
                text = text[:call.end()]+re.sub(r",\s*view\s*(?=,|$)", "", text[call.end():end])+text[end:]
                break
    return text


def _constants(text):
    """What Metal calls const is only never written to. GLSL 4.10 takes the word for what the compiler knows beforehand. So it stays
    for constexpr, and for whole numbers made of numbers and of others like them, which may be the length of a list."""
    whole = re.findall(r"\b(const(?:expr)?\s+(?:constant\s+)?)?u?int\s+(\w+)", text)
    known = {"int", "uint"}
    changing = {name for fixed, name in whole if not fixed}                        # somewhere else it is no constant

    again = True
    while again:                                                                   # nor where one const is made of what is known later
        again = False
        for listed in re.findall(r"\bconst(?:expr)?[ \t]+(?:constant\s+)?u?int\s+(\w+\s*=[^;]*)", text):
            names = set(re.findall(r"(\w+)\s*=(?!=)", listed))
            made = set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", listed))-names-known
            if not names <= changing and (made & changing or made-set(name for _, name in whole)):
                changing |= names
                again = True

    def one(m):
        names = set(re.findall(r"(\w+)\s*=(?!=)", m[2] or ""))
        if names and set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", m[2])) <= known | names:
            known.update(names-changing)
            return m[0]
        return m[0] if m[1] == "constexpr" else m[0][len(m[1]):].lstrip()
    return re.sub(r"\b(const|constexpr)[ \t]+(?:(?:constant\s+)?u?int\s+(\w+\s*=[^;]*))?", one, text)


def metal_to_glsl(text):
    """Translate the Metal snippets that Ashen shots use into GLSL 4.10."""
    text = _constants(_without_view(text))
    for pattern, replacement in TYPES:
        text = re.sub(pattern, replacement, text)
    return text


def shader(module, core_text=None):
    """Build the full core.glsl source for a shot module's hooks."""
    source = core_text if core_text is not None else CORE.read_text()
    for name in HOOKS:
        body = module.get("GLSL_" + name)
        if body is None:
            body = module.get(name, "")
            body = metal_to_glsl(body) if body else ""
        if not body:
            continue
        if name != "COMMON":
            extra = ""
            if name in ("MATERIAL", "SURFACE"):
                extra = "float tag = fragIn.tag;"
            elif name == "POST":
                extra = "vec2 uv = (vec2(xy) + .5) / view.viewportAndFlags.xy;"
            body = "{ float t = view.zenithAndTime.w; " + extra + "\n" + body + "\n}"
        source = source.replace("// ASHEN_" + name, f"// {name} from the shot\n{body}\n// end of {name}")
        if name in ("MOVE", "MATERIAL", "SURFACE") and re.search(r"\bdata\b", body):
            source = source.replace("// ASHEN_DATA ", "")
    return source


def opened(file, text, data, sites):
    """A shot as it is, in another process."""
    shot = Script(file, text=text)
    shot.data = data
    shot.sites.update(sites)
    return shot


class Script(_metal.Script):
    def __reduce__(self):
        return opened, *super().__reduce__()[1:]

    @staticmethod
    def shader(module):
        return shader(module).encode()
