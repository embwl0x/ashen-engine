"""Bake cosine-weighted sky visibility at every static mesh vertex on the local GPU."""
import math
import numpy as np
import moderngl as gl
from .route import view

def bake(c,verts,keep):
    n=len(verts)
    vbo=keep(c.buffer(np.ascontiguousarray(verts[:,:6]).tobytes()))
    vert='#version 330\nin vec3 p;uniform mat4 light;void main(){gl_Position=light*vec4(p,1.);}'
    dp=keep(c.program(vertex_shader=vert,fragment_shader='#version 330\nvoid main(){}'))
    test=keep(c.program(vertex_shader="""#version 330
    in vec3 p,n;uniform mat4 light;uniform vec3 direction;uniform sampler2D sm;out vec2 visibility;
    void main(){
      float cosine=max(0.,dot(n,direction));vec4 q=light*vec4(p+n*.095+direction*.035,1.);
      vec3 uv=q.xyz*.5+.5;float vis=1.;
      if(all(greaterThan(uv,vec3(.002)))&&all(lessThan(uv,vec3(.998))))
         vis=step(uv.z-.00024,texture(sm,uv.xy).r);
      visibility=vec2(cosine*vis,cosine);
    }""",varyings=['visibility']))
    caster=keep(c.buffer(np.ascontiguousarray(verts[verts[:,8]<21,:3]).tobytes()))
    geom=keep(c.vertex_array(dp,[(caster,'3f','p')]));points=keep(c.vertex_array(test,[(vbo,'3f 3f','p','n')]))
    dep=keep(c.depth_texture((3072,3072)));dep.compare_func='';dep.filter=(gl.NEAREST,gl.NEAREST)
    fb=keep(c.framebuffer(depth_attachment=dep));empty=keep(c.simple_framebuffer((1,1)))
    out=keep(c.buffer(reserve=n*8));sums=np.zeros((n,2),np.float32)
    center=np.array([0.,51.,42.]);test['sm']=0
    for j in range(20):
        z=(j+.5)/20;a=j*2.39996323
        d=np.array([math.sqrt(1-z*z)*math.cos(a),math.sqrt(1-z*z)*math.sin(a),z])
        v,*_=view(center+d*465,-d);o=np.diag([1/245,1/245,-2/960,1]);o[2,3]=-1
        data=(o@v).T.astype('f4').tobytes();dp['light'].write(data);test['light'].write(data);test['direction']=tuple(d)
        fb.use();c.enable(gl.DEPTH_TEST);fb.clear(depth=1);geom.render()
        empty.use();dep.use(0);points.transform(out,mode=gl.POINTS)
        sums+=np.frombuffer(out.read(),np.float32).reshape(-1,2)
    ao=np.clip((sums[:,0]+.35)/(sums[:,1]+.35),.09,1).astype(np.float32)
    return ao
