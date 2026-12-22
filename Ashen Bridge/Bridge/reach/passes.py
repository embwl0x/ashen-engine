"""Ashen Reach 0.1.0rc6. World for Core's ordered_v1 API, metres and seconds."""
from contextlib import ExitStack
from hashlib import sha256
import moderngl as gl
import numpy as np
from PIL import Image

from ashen_core.ordered_v1 import Sample
from . import ambient, landscape, route
from .mesh import norm, STONE, FALL
from .resources import inputs, DEM

PATTERN = ((-.375,-.125),(.125,-.375),(-.125,.375),(.375,.125),
           (-.438,.188),(.312,-.312),(.062,.438),(-.188,-.062))
SUN = (-.88,-.31,.38)
LAYOUT = ('3f 3f 2f 1f 3f','in_pos','in_norm','in_uv','in_mat','in_tint')

# Local depth passes for masonry and alpha-tested vegetation.
ZVERT = '#version 330\nin vec3 in_pos;uniform mat4 vp;void main(){gl_Position=vp*vec4(in_pos,1);}'
ZFRAG = '#version 330\nvoid main(){}'
LVER = """#version 330
in vec3 p;in vec2 uv;in float material;out vec2 st;flat out int id;uniform mat4 vp;
void main(){st=uv;id=int(material+.5)-21;gl_Position=vp*vec4(p,1);}"""
LFRAG = """#version 330
in vec2 st;flat in int id;uniform sampler2D leaves;
void main(){vec2 off=vec2(id%2,id<2?1:0);if(texture(leaves,(off+st)*.5).a<.35)discard;}"""


def matrix(program, name, a):
    program[name].write(np.asarray(a.T,dtype='f4').tobytes())


def fingerprint(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


class Reach:
    version = 1

    def __init__(self, east=0., stone=(1.,1.,1.)):
        self.east = east
        self.stone = stone
        self.paths = inputs()
        self.prepare = (self.programs, self.geometry, self.visibility, self.upload,
                        self.textures, self.shadow_far, self.shadow_near, self.effects)
        self.stages = (self.camera, self.sky, self.surfaces, self.waterfalls,
                       self.plumes, self.air, self.sparks, self.grade)
        self.report = dict(east_m=east, stone_rgb=stone, sun=SUN)

    def samples(self, k):
        if not 0 <= k < 240:
            raise ValueError("Outside the eight-second route")
        return tuple(Sample(max(0.,min(8.,(k+((i+.5)/8-.5)*.39)/30)),x,y)
                     for i,(x,y) in enumerate(PATTERN))

    def bind(self, host):
        self.c, self.out, self.keep = host.context, host.display, host.keep
        self.w, self.h = self.out.size

    def programs(self):
        c, keep = self.c, self.keep
        def shader(name):
            return self.paths['shaders/'+name].read_text(encoding='utf8')
        def pair(v,f):
            return keep(c.program(vertex_shader=v,fragment_shader=f))
        def screen(name):
            prog = pair(shader('screen.vert'),shader(name+'.frag'))
            return prog, keep(c.vertex_array(prog,[]))
        self.world = pair(shader('world.vert'),shader('world.frag'))
        self.sky_p,self.skyvao = screen('sky')
        self.vol,self.volvao = screen('volume')
        self.post,self.postvao = screen('post')
        self.air_p,self.airvao = screen('air')
        self.air_p['depthTex'],self.air_p['field'] = 7,6
        self.depth_p = pair(ZVERT,ZFRAG)
        self.leaf_p = pair(LVER,LFRAG)

    def geometry(self):
        b, self.fire, self.spray = landscape.build(self.paths[DEM])
        ids, sizes = np.unique(b[:,8],return_counts=True)
        self.report.update(triangles=len(b)//3, geometry=fingerprint(b),
                           materials={int(m):int(n)//3 for m,n in zip(ids,sizes)},
                           fires=self.fire.tolist(), spray=self.spray.tolist())
        if tuple(self.stone) != (1.,1.,1.):
            b[b[:,8]==STONE,9:12] *= np.asarray(self.stone,'f4')
        falls = b[:,8]==FALL
        self.opaque, self.ribbons = b[~falls], b[falls]
        self.report.update(opaque=fingerprint(self.opaque),fall=fingerprint(self.ribbons))

    def visibility(self):
        with ExitStack() as scratch:
            def keep(item):
                scratch.callback(item.release)
                return item
            self.ao = ambient.bake(self.c,self.opaque,keep)
        self.out.use()  # Restore a live target after releasing the visibility framebuffer.
        self.report.update(ao=fingerprint(self.ao), ao_range=np.percentile(self.ao,[1,25,50,95]).tolist())

    def upload(self):
        c, keep = self.c, self.keep
        def buf(v):
            return keep(c.buffer(np.ascontiguousarray(v).tobytes()))
        a = self.opaque
        ao = buf(self.ao)
        self.vao = keep(c.vertex_array(self.world,[(buf(a),*LAYOUT),(ao,'1f','in_ao')]))
        # Falls intentionally have no sky visibility attribute.
        self.fallvao = keep(c.vertex_array(self.world,[(buf(self.ribbons),*LAYOUT)],skip_errors=True))
        solid = buf(a[a[:,8]<21,:3])
        self.depthvao = keep(c.vertex_array(self.depth_p,[(solid,'3f','in_pos')]))
        leaf = buf(a[a[:,8]>=21][:,[0,1,2,6,7,8]])
        self.leafvao = keep(c.vertex_array(self.leaf_p,[(leaf,'3f 2f 1f','p','uv','material')]))
        del self.ao, self.opaque, self.ribbons

    def textures(self):
        c, keep = self.c, self.keep
        def texture(name, mode='RGB', explicit_filter=False):
            with Image.open(self.paths['artwork/'+name+'.png']) as im:
                img = im.convert(mode).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            tex = keep(c.texture(img.size,len(mode),img.tobytes()))
            tex.build_mipmaps()
            if explicit_filter:
                tex.filter = gl.LINEAR_MIPMAP_LINEAR,gl.LINEAR
            tex.anisotropy = 4 if mode=='RGBA' else 8
            return tex
        self.leaves = texture('foliage','RGBA')
        self.leaves.use(10)
        self.leaf_p['leaves'] = self.world['leaves'] = 10
        self.maps = [texture(f,explicit_filter=True) for f in ('ashlar','cliff','facades','sky')]
        self.rng = np.random.default_rng(5639)
        arr = self.rng.integers(0,256,(64,64,64),dtype=np.uint8)
        self.field = keep(c.texture3d((64,64,64),1,arr.tobytes()))
        self.field.filter = gl.LINEAR,gl.LINEAR
        self.tiles = [texture(f) for f in ('slate','flagstones')]
        self.world['slates'],self.world['paving'] = 8,9
        self.sun = norm(SUN)
        self.shadows = []

    def shadow_far(self):
        self.shadow('Far',[0,84,20],215,4096)

    def shadow_near(self):
        self.shadow('Near',[0,-37,40],54,3072)

    def shadow(self, name, centre, radius, size):
        c, keep = self.c, self.keep
        v,*_ = route.view(np.array(centre)+self.sun*390,-self.sun)
        o = np.diag([1/radius,1/radius,-2/820,1])
        o[2,3] = -1
        light = o@v
        matrix(self.world,'light'+name,light)
        tex = keep(c.depth_texture((size,size)))
        tex.compare_func = ''
        tex.filter = gl.NEAREST,gl.NEAREST
        tex.repeat_x = tex.repeat_y = False
        fb = keep(c.framebuffer(depth_attachment=tex))
        fb.use()
        c.enable(gl.DEPTH_TEST)
        fb.clear(depth=1)
        matrix(self.depth_p,'vp',light)
        self.depthvao.render()
        matrix(self.leaf_p,'vp',light)
        self.leafvao.render()
        self.shadows.append(tex)

    def effects(self):
        c, keep, size = self.c, self.keep, self.out.size
        self.hdr = keep(c.texture(size,4,dtype='f2'))
        self.hdr.repeat_x = self.hdr.repeat_y = False
        self.depth = keep(c.depth_texture(size))
        self.depth.compare_func = ''
        self.depth.repeat_x = self.depth.repeat_y = False
        self.scene = keep(c.framebuffer([self.hdr],self.depth))
        self.top = keep(c.framebuffer([self.hdr]))
        for i,name in enumerate(('masonry','cliff','facades','sky','shadowFar','shadowNear','field')):
            self.world[name] = i
        self.sky_p['sky'], self.vol['field'], self.vol['depthTex'] = 3,6,7
        self.world['sun'] = tuple(self.sun)
        fires = np.zeros((24,4),'f4')
        fires[:len(self.fire)] = self.fire
        self.world['fires'].write(fires.tobytes())
        self.world['fireCount'] = len(self.fire)
        self.post['hdr'], self.post['depthTex'], self.post['pixel'] = 0,7,(1/self.w,1/self.h)
        self.ember = keep(c.program(vertex_shader=self.paths['shaders/embers.vert'].read_text(),
                                    fragment_shader=self.paths['shaders/embers.frag'].read_text()))
        e, rng = [], self.rng
        for x,y,z,s in self.fire:
            for _ in range(76):
                e.append([x+rng.normal()*s*1.7,y+rng.normal()*s,z+.8*s,s,
                          rng.random(),rng.uniform(.11,.31),rng.uniform(0,20),rng.random()])
        eb = keep(c.buffer(np.array(e,'f4').tobytes()))
        self.evao = keep(c.vertex_array(self.ember,[(eb,'4f 4f','spawn','param')]))
        self.ember['pixelH'] = float(self.h)
        self.sources = [(list(f),i+.13*i) for i,f in enumerate(self.fire)]
        for i,(x,y,z,width) in enumerate(self.spray):
            self.sources.append(([x,y,z,-max(.7,width*.51)],float(30+i)))
        self.report.update(embers=len(e), targets=list(size))

    def camera(self, sample):
        p,d,r,angle = route.camera(sample.seconds)
        p[0] += self.east
        v,_,_ = route.view(p,d,r)
        proj = route.perspective(angle,self.w/self.h)
        proj[0,2] += 2*sample.dx/self.w
        proj[1,2] += 2*sample.dy/self.h
        self.vp = proj@v
        self.inv = np.linalg.inv(self.vp)
        self.p, self.d = p,d

    def sky(self, sample):
        c = self.c
        for i,tex in enumerate(self.maps+self.shadows+[self.field]):
            tex.use(i)
        for i,tex in enumerate(self.tiles):
            tex.use(8+i)
        self.leaves.use(10)
        self.scene.use()
        c.viewport = 0,0,self.w,self.h
        self.scene.clear(0,0,0,1,depth=1)
        c.disable(gl.DEPTH_TEST|gl.BLEND)
        matrix(self.sky_p,'invVP',self.inv)
        self.sky_p['eye'],self.sky_p['clock'] = tuple(self.p),sample.seconds
        self.skyvao.render(vertices=3)

    def surfaces(self, sample):
        self.c.enable(gl.DEPTH_TEST)
        self.c.depth_func = '<='
        matrix(self.world,'vp',self.vp)
        self.world['eye'],self.world['clock'] = tuple(self.p),sample.seconds
        self.vao.render()

    def waterfalls(self, sample):
        self.c.enable(gl.BLEND)
        self.c.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        self.scene.depth_mask = False
        self.fallvao.render()
        self.scene.depth_mask = True

    def plumes(self, sample):
        c,w,h = self.c,self.w,self.h
        p,d,vp = self.p,self.d,self.vp
        self.top.use()
        self.depth.use(7)
        c.disable(gl.DEPTH_TEST)
        c.enable(gl.BLEND)
        c.blend_func = gl.ONE,gl.ONE_MINUS_SRC_ALPHA
        matrix(self.vol,'invVP',self.inv)
        self.vol['eye'],self.vol['clock'] = tuple(p),sample.seconds
        for source,seed in sorted(self.sources,key=lambda b:-np.dot(np.array(b[0][:3])-p,d)):
            s = abs(source[3])
            low,high = ([-13,-8,-2],[17,8,12]) if source[3]<0 else ([-6,-7,-2],[29,12,49])
            corners = np.array([[x,y,z] for x in [low[0],high[0]] for y in [low[1],high[1]]
                                for z in [low[2],high[2]]])*s+source[:3]
            clip = np.column_stack([corners,np.ones(8)])@vp.T
            if np.all(clip[:,3]<.14):
                continue
            if np.any(clip[:,3]<.14):
                rect = (0,0,w,h)
            else:
                xy = (clip[:,:2]/clip[:,3:4]*.5+.5)*[w,h]
                lo = np.maximum(0,np.floor(xy.min(0))-1).astype(int)
                hi = np.minimum([w,h],np.ceil(xy.max(0))+1).astype(int)
                if np.any(hi<=lo):
                    continue
                rect = tuple(map(int,[*lo,*(hi-lo)]))
            c.scissor = rect
            self.vol['source'],self.vol['seed'] = tuple(source),seed
            self.volvao.render(vertices=3)
        c.scissor = None

    def air(self, sample):
        matrix(self.air_p,'invVP',self.inv)
        self.air_p['eye'],self.air_p['clock'] = tuple(self.p),sample.seconds
        self.airvao.render(vertices=3)

    def sparks(self, sample):
        self.scene.use()
        self.c.enable(gl.DEPTH_TEST|gl.PROGRAM_POINT_SIZE)
        self.scene.depth_mask = False
        matrix(self.ember,'vp',self.vp)
        self.ember['clock'] = sample.seconds
        self.evao.render(mode=gl.POINTS)
        self.scene.depth_mask = True

    def grade(self, sample):
        self.c.disable(gl.BLEND|gl.DEPTH_TEST)
        self.out.use()
        self.hdr.build_mipmaps()
        self.hdr.filter = gl.LINEAR_MIPMAP_LINEAR,gl.LINEAR
        self.hdr.use(0)
        self.depth.use(7)
        self.post['clock'] = sample.seconds
        self.postvao.render(vertices=3)
