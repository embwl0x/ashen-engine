"""Continuous Hermite camera rig. Timing in seconds, position in metres, lens in degrees."""
import math
import numpy as np
from scipy.interpolate import CubicSpline
from .mesh import norm

# Aim directions are keyed separately from translation so the landmark leads the turn.
# x, north, height, yaw (degrees east of north), pitch, roll, vertical field of view.
KEYS=np.array([
 [0.00,-64,-185,77, 15, 2, -4,47],
 [1.00,-38,-130,59, 14, 1.5,-5,50],
 [2.12,-19,-91,51, 13, 1.4, 2,56],
 [3.05,-4.0,-63,45, 7, 2.0, 7,61],
 [3.83, 2.4,-46,41.7,-4, 3.6, 3,62],
 [4.55, 1.25,-33.8,40.9,-7, 4.8,-8,63],
 [5.18,-.34,-25.4,40.65,-4.8,4.9,-11,64],
 [5.80,-.95,-17.0,40.4, 1, 6.0,-5,61],
 [6.42,-.30,-11.8,39.4, 1.6,6.9, 0.8,60],
 [7.20, .64,-8.2,39.8,-3.0,8.2, 0.2,55.6],
 [8.00, 1.02,-7.0,40.0,-4.4,8.9, 0.0,54.7],
])
curve=CubicSpline(KEYS[:,0],KEYS[:,1:],axis=0,bc_type=((1,[17,48,-8,2,-.15,-2,1]),(1,[.10,.44,-.02,.1,.12,0,-.04])))
def camera(t):
    x,y,z,yaw,pitch,roll,fov=curve(np.clip(t,0,8))
    yaw,pitch,roll=np.radians([yaw,pitch,roll])
    pitch-=math.radians(5.5+2.1*np.clip((t-4.7)/2.6,0,1))
    return np.array([x,y,z+18.]),np.array([math.sin(yaw)*math.cos(pitch), math.cos(yaw)*math.cos(pitch), math.sin(pitch)]),roll,fov

def view(p,d,roll=0):
    side=norm(np.cross(d,[0,0,1]));up=np.cross(side,d)
    r=side*math.cos(roll)+up*math.sin(roll);u=up*math.cos(roll)-side*math.sin(roll)
    V=np.eye(4);V[:3,:3]=np.array([r,u,-d]);V[:3,3]=-V[:3,:3]@p
    return V,r,u
def perspective(fov,aspect,near=.14,far=2700):
    f=1/math.tan(math.radians(fov/2))
    return np.array([[f/aspect,0,0,0],[0,f,0,0],[0,0,(far+near)/(near-far),2*far*near/(near-far)],[0,0,-1,0]],float)
