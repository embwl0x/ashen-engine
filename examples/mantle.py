"""A strip of red silk in the updraft."""
DURATION = 1.5


def build(s,t):
    s.camera((1.65,.93,1.74),(0,.14,.89),36)
    s.light(time=8.9,wind=(4,9),clouds=.46,haze=.04)
    s.sculpt("dragon",do="fly",wear=dict(like="cape",span=19,length=62,flare=11,made="silk",offset=[0,-4,2]))
