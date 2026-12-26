DURATION = 2

def build(s,t):
    u = min(1,s.u*1.1)
    u = u*u*(3-2*u)
    h = .12*(10000/.12)**u
    s.camera((0,-.27-h*.31,h),(0,h*(3.7-2.3*u**3),h*(1.7-2.1*u**3)-.14),45,near=max(.015,h*.002))
    s.light(time=15.8,haze=.14)
    land = s.land("alps")
    pebble = dict(chips=0,oval=.74,profile=[[-.7,.4],[0,1],[.55,.91],[.9,.65],[1,0]])
    s.plant(dict(like="boulder",spread=1.42,body=pebble),(0,0,land.at(0,0)["height"]),height=.086)
