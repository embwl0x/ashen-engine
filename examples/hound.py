"""A copper hound on the bank."""
DURATION = 1.2

def build(s,t):
    s.camera((1.54,-1.61-.86*t,.49),(0,-.86*t,.39),24)
    s.light((.33,.7,.58),3.6,color=(1,.73,.48),ambient=.57,fog=.08,horizon=(.65,.53,.41))
    s.floor("#665647",made="earth")
    s.person(rig=dict(like="dog",belly="#edd6ac"),do=[dict(like="trot",travel=1.032,by=DURATION)])
