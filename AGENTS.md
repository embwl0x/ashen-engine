# Directing an original shot on Apple Silicon

Use the Mac launcher from the checkout root. Leave the two original release trees intact. For a new idea, write a small trusted Python file under `takes/` or in your working folder. Absolute paths work. Start with the subject, the camera move and what changes by the last frame.

```python
DURATION = 5
def build(s, t):
    s.orbit(7 - 2*s.u, -105 + 32*s.u, 12, (0,0,1.4))
    s.light((-.5,.7,.24), clouds=.42)
    s.water()
    s.add("ring", "#fcc16a", (0,0,1.4), 1.2, (80,0,35*t), metallic=.9)
```

- `./run.sh shot FILE.py board` returns a six-frame sheet. Look at it before final export. For one moment use `./run.sh shot FILE.py --at 2`. Read the short JSON result first. The receipt has full details.
- `./run.sh shot FILE.py render --size 4k --fps 60` streams frames to a new movie. Use the requested format. A file in `takes/` is local.
- Each call to `build(s,t)` starts fresh. Time is seconds, `s.u` is normalized time, Z is up, angles use degrees. Use seeded randomness or cache geometry outside the function.
- Add a primitive or a Core Mesh with `s.add(shape, color, pos, scale, rot, tag=1)`. For custom Metal set module strings `COMMON`, `SKY`, `SURFACE`, `POST`. For stereo audio define `score(t)`. See [the shot API](STUDIO.md#python-shots) or [a complete film](examples/observatory.py).
- For data edits or MCP use `./run.sh agent guide`, then `./run.sh agent preview start`. Pass the returned revision and only the changes via `--patch`. Use `agent schema` only when needed. Python shots run local code. MCP accepts data only.
