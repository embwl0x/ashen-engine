"""Ashen Bridge 0.1.0rc6. Run with the installed Core interpreter, -I -B.
Full-size checks: bridge.py gate "Landmarks" | After permission: bridge.py full "Original flight"
"""
import argparse, ctypes, hashlib, json, math, os, sys, time
from pathlib import Path
start=time.perf_counter()
if not sys.flags.isolated or not sys.dont_write_bytecode:
    raise SystemExit('Use the installed Python with -I -B.')
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('mode',choices=['still','preview','photo','gate','full','crossing'])
ap.add_argument('folder',type=Path)
ap.add_argument('--edit',type=Path,help='JSON settings next to bridge.py. Omit to reset.')
ap.add_argument('--rtx',action='store_true',help='Require the matched RTX 3060 Laptop GPU')
opt=ap.parse_args()
root=Path(__file__).resolve().parent
out=opt.folder.resolve()
if out.exists() or out.is_relative_to(root):
    raise SystemExit('Choose an unused take name outside the pack. Your earlier takes are safe.')
if opt.edit and (opt.edit.name!=str(opt.edit) or opt.edit.suffix!='.json'):
    raise SystemExit('Choose a JSON file beside bridge.py, e.g. --edit Lower.json')
if opt.mode=='gate' and opt.edit:raise SystemExit('The three control frames require original settings.')
# A private, empty bytecode prefix forces source compilation with no cache writes.
sys.pycache_prefix=str(out/'unused')
site=Path(sys.prefix).resolve()/'Lib/site-packages'
std=Path(sys.base_prefix).resolve()
opened=set()
denied=[]
declared={root/'pins.json',Path(__file__).resolve()}
if opt.edit:declared.add(root/opt.edit)
def prohibit(msg):
    denied.append(msg)
    raise PermissionError(msg)
def watch(event,arg):
    if (event.startswith('socket.') and event!='socket.gethostname') or event in ('subprocess.Popen','os.system','os.startfile','os.exec','os.spawn','os.posix_spawn'):
        prohibit(event)
    if event!='open' or not isinstance(arg[0],(str,bytes)):return
    path=Path(os.fsdecode(arg[0])).absolute()
    if path==Path(os.devnull).absolute():return
    path=path.resolve()
    flags=arg[2] or 0
    writing=flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
    if writing:
        if path==out:return  # tempfile opens the directory with a custom opener before its .tmp file
        if path.parent==out and path.suffix in ('.tmp','.json','.html'):return
        prohibit('Unexpected output '+path.name)
    if (path.suffix=='.pyc' or path==std/'python314.zip') and not path.exists():return
    runtime=path.is_relative_to(site) or path.is_relative_to(std/'Lib') or path.is_relative_to(std/'DLLs')
    if (path not in declared and not runtime) or path.suffix.lower() in ('.pyc','.npy','.npz','.mp4','.mov','.bin','.pickle'):
        prohibit('Undeclared input '+path.name)
    if path.suffix.lower() in ('.png','.tif','.jpg','.jpeg','.bmp') and path not in declared:
        prohibit('Unexpected media '+path.name)
    opened.add(path)
sys.addaudithook(watch)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def plain(f):
    return f.is_file() and f.resolve()==f and f.stat().st_nlink==1 and not (f.lstat().st_file_attributes & 1024)
if not plain(root/'pins.json') or sha(root/'pins.json')!='64688521e57bd5c8f12ecb09271fd4b161fce00da54bcb3c04c8d8032dff3097':
    raise SystemExit('Changed or linked pins.json. Restore a verified Bridge folder.')
if opt.edit and not plain(root/opt.edit):
    raise SystemExit('Missing or linked settings. Choose a local copy beside bridge.py.')
pins=json.loads((root/'pins.json').read_bytes())
for base,table in ((root,pins['files']),(site/'ashen_core',pins['core_files'])):
    for name,digest in table.items():
        path=base/name
        if not plain(path):
            raise SystemExit('Missing or linked '+name+'. Restore the matching Bridge kit and Core in a fresh folder. Meridian still works with Core alone.')
        if base==root:declared.add(path)
        if sha(path)!=digest:raise SystemExit('Changed '+name+'. Restore the matching trusted version.')
from importlib import metadata
for package,version in pins['runtime'].items():
    try:installed=metadata.version(package)
    except metadata.PackageNotFoundError:installed='absent'
    if installed!=version:raise SystemExit(f'Expected {package} {version}, found {installed}. Follow the setup in BRIDGE.md.')
settings=dict(lower_metres=0,sun_xyz=[-.88,-.31,.38],stone_rgb=[1,1,1],slate_blocks=False)
if opt.edit:
    try:values=json.loads((root/opt.edit).read_bytes())
    except ValueError:raise SystemExit('Check the four settings in your take. See BRIDGE.md.')
    def vec(a,lo,hi):return isinstance(a,list) and len(a)==3 and all(type(x) in (int,float) and lo<=x<=hi for x in a)
    if not (type(values) is dict and values.keys()==settings.keys() and type(values["lower_metres"]) in (int,float) and 0<=values['lower_metres']<=3 and vec(values['sun_xyz'],-1,1) and values['sun_xyz'][2]>.05 and vec(values['stone_rgb'],0,2) and type(values['slate_blocks'])==bool):
        raise SystemExit('Check the four settings in your take. See BRIDGE.md.')
    settings=values
sys.path.insert(0,str(root))
from ashen_core import Renderer
from ashen_core.ordered_v1 import render,Sample
from reach.passes import Reach,norm
import numpy as np

class Direction(Reach):
    def textures(self):
        super().textures()
        self.sun=norm(settings['sun_xyz'])
        if settings['slate_blocks']:
            # Slate replaces the masonry sampler. Slates on roofs and paving keep their own bindings.
            self.maps[0]=self.tiles[0]
    def camera(self,sample):
        super().camera(sample)
        if not settings['lower_metres']:return
        # Ease down over the approach and rise again after the gate. Keep roll, aim and lens.
        u=max(0.,min(1.,(sample.seconds-3.1)/1.45,(7.15-sample.seconds)/1.35))
        down=settings['lower_metres']*u*u*(3-2*u)
        self.p[2]-=down
        self.vp[:,3]+=self.vp[:,2]*down
        self.inv=np.linalg.inv(self.vp)

class Draft(Direction):
    def samples(self,k):return (Sample(k/30),)

draft=opt.mode in ('still','preview')
indices={'still':[143],'preview':range(0,240,5),'photo':[143],'gate':[0,143,239],
         'full':range(240),'crossing':range(122,182)}[opt.mode]
size=(640,360) if draft else (1920,1080)
kind=Draft if draft else Direction if opt.edit else Reach
scene=kind(stone=settings['stone_rgb'])
scene.report.update(sun=settings['sun_xyz'],settings=settings)
# Empty take, one binding, no resume, no reference file or fallback branch.
out.mkdir(parents=True,exist_ok=False)
if any(out.iterdir()):raise RuntimeError('Expected empty take')
with Renderer(*size,samples=1,shadow_size=64) as r:
    gl=r.device['GL_RENDERER']
    if (opt.rtx and 'RTX 3060 Laptop GPU' not in gl) or any(k in gl.lower() for k in ('llvmpipe','swiftshader','basic render','gdi generic')):
        raise SystemExit('Wrong graphics adapter for this take. Check the active OpenGL device.')
    print(gl,opt.mode,len(indices),flush=True)
    data=render(r,scene,[(k,out/f'F{k:03}.png') for k in indices])
    if r.ctx.error!='GL_NO_ERROR':raise RuntimeError('OpenGL error')
if denied or not set(scene.paths.values()).issubset(opened) or len(scene.paths)!=17:
    message='Incomplete take. Resource audit failed. Keep this folder out of comparisons. Check the failure before retrying under a fresh name. Never bypass an audit.'
    print(message, file=sys.stderr, flush=True)
    (out/'Incomplete.html').write_text('<!doctype html><title>Incomplete take</title><h1>Incomplete take</h1><p>'+message+'</p>', encoding='utf8')
    raise RuntimeError(('Resource audit incomplete',sorted(set(denied))))
class Memory(ctypes.Structure):
    _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
m=Memory()
m.cb=ctypes.sizeof(m)
if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),m.cb):raise OSError('Memory counters')
def label(p):
    for key,base in [('pack',root),('env',site),('python',std)]:
        if p.is_relative_to(base):return key+'/'+p.relative_to(base).as_posix()
    raise ValueError(p)
data.update(elapsed_s=time.perf_counter()-start,cpu_s=time.process_time(),peak_working_set_bytes=m.peak,
            scene=scene.report,mode=opt.mode,edit=str(opt.edit) if opt.edit else None,pid=os.getpid(),
            fps=6 if opt.mode=='preview' else 30,kit=pins['kit'],manifest=pins['manifest'],pins_sha256=sha(root/'pins.json'),
            opened=sorted(label(p) for p in opened),denied=denied,resources=sorted(scene.paths))
(out/'receipt.json').write_text(json.dumps(data,indent=2))
(out/'settings.json').write_text(json.dumps(settings,indent=2))
names=[f'F{k:03}.png' for k in indices]
(out/'View.html').write_text('''<!doctype html><meta charset="utf-8"><title>Bridge take</title>
<style>body{background:#111618;color:#eee;font:17px system-ui;margin:3vw}img{max-width:100%;max-height:78vh;display:block;margin:15px 0}button{padding:.5em 1em}</style>
Ashen Reach &nbsp; / &nbsp; '''+(opt.edit.stem if opt.edit and opt.edit.stem.isalnum() else 'Bridge')+''' &nbsp; <span></span>
<img alt="Rendered frame"><button>Play / pause</button> &nbsp; <a style="color:#fc9" href="settings.json">Saved settings</a>
<script>let f='''+json.dumps(names)+''',i=0,t;const show=()=>{document.querySelector("img").src=f[i];document.querySelector("span").textContent=f[i]};show();
let b=document.querySelector("button");b.hidden=f.length===1;b.onclick=()=>{if(t){clearInterval(t);t=null}else t=setInterval(()=>{i=(i+1)%f.length;show()},1000/'''+str(data['fps'])+''')};</script>''',encoding='utf8')
if draft:
    print("Internal diagnostic complete. Keep it separate from the full-size pictures.",flush=True)
else:
    print('Saved',len(names),'in',round(data['elapsed_s'],2),'seconds',flush=True)
