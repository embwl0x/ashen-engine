DURATION = 10
def build(s,t):
    s.light(direction=(.82,.46,.52),power=3.8,color=(1,.74,.51),ambient=.34,horizon=(.1,.16,.19))
    s.floor("#635449",made="wood")
    s.add("cylinder","#74361f",(-.3325,-2.08,0),(.44,.44,.45),name="stool",rot=(0,0,90),made="wood")
    s.add("cylinder","#345459",(.1,-2.43,0),(.37,.37,.77))
    s.add("mug","#eca363",(.1,-2.4,.77),.88,rot=(0,0,-90),name="cup",roughness=.22)
    s.person(do=["walk to the stool","sit","drink from the cup","stand up","wave by 10"],seed=3)
    s.orbit(3.65,-17-51*min(1,t/5),6,(-.1,-2.08,1),34-19*max(0,min(1,t-4,8.3-t)))
