"""Choose fonts and order runs for both flat titles and solid letters."""
import ctypes as ct
from functools import lru_cache
from itertools import groupby
import unicodedata


@lru_cache(maxsize=4096)
def _script(char):
    """Use the shaper's Unicode data. Common and inherited characters return None."""
    import uharfbuzz as hb
    buf = hb.Buffer()
    buf.add_str(char)
    buf.guess_segment_properties()
    return buf.script


def font_runs(words, own, instead):
    """Split on font or script changes, with marks and punctuation kept in context."""
    script = which = None
    start = 0
    for i, char in enumerate(words):
        font = which if i and unicodedata.combining(char) else instead(own, char)
        current = _script(char)
        if i and (font != which or (script and current and script != current)):
            yield start, which, words[start:i]
            start = i
            script = None
        script = current or script
        which = font
    if start < len(words):
        yield start, which, words[start:]


@lru_cache(maxsize=1)
def _bidi():
    """Load the same optional system library used for Linux titles."""
    try:
        lib = ct.CDLL("libfribidi.so.0")
    except OSError:
        return None
    u32, index, level = ct.c_uint32, ct.c_int, ct.c_byte
    lib.fribidi_get_bidi_type.argtypes = [u32]
    lib.fribidi_get_bidi_type.restype = u32
    lib.fribidi_log2vis.argtypes = [ct.POINTER(u32), index, ct.POINTER(u32), ct.POINTER(u32),
                                   ct.POINTER(index), ct.POINTER(index), ct.POINTER(level)]
    lib.fribidi_log2vis.restype = level
    return lib


def visual_runs(words, own, instead, bidi=_bidi):
    """Resolve direction across fonts, then shape logical substrings in visual order."""
    types = {unicodedata.bidirectional(c) for c in words}
    rtl = not types.isdisjoint({"R", "AL", "RLE", "RLO", "RLI"})
    lib = bidi() if rtl or "AN" in types else None
    if lib is None:
        runs = list(font_runs(words, own, instead))
        # HarfBuzz can still shape a single right-to-left run.
        if rtl and (len(runs) > 1 or types.intersection({"L", "EN", "AN", "RLE", "RLO", "RLI"})):
            raise ValueError("Mixed-direction text needs FriBidi. Install libfribidi0 on Debian or Ubuntu")
        for start, which, chars in runs:
            yield start, which, chars, "ltr" if not rtl and "AN" in types else None
        return
    n = len(words)
    text = (ct.c_uint32*n)(*map(ord, words))
    positions, levels = (ct.c_int*n)(), (ct.c_byte*n)()
    # Start neutral so the first strong character determines the line direction.
    base = ct.c_uint32(lib.fribidi_get_bidi_type(ord("!")))
    if not lib.fribidi_log2vis(text, n, ct.byref(base), None, positions, None, levels):
        raise ValueError("Could not resolve text direction")
    runs = []
    offset = 0
    for level, group in groupby(levels):
        end = offset + sum(1 for _ in group)
        direction = "rtl" if level % 2 else "ltr"
        for start, which, chars in font_runs(words[offset:end], own, instead):
            runs.append((offset + start, which, chars, direction))
        offset = end
    yield from sorted(runs, key=lambda run: positions[run[0]])
