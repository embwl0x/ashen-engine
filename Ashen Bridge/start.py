"""Ashen Reach 0.1.0rc6 setup. Keep the small setup check internal. No automatic movie."""
from pathlib import Path
import runpy
import sys,os,subprocess,json,time,shutil,platform,hashlib,argparse
home=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('new_folder',type=Path)
parser.add_argument('--core',type=Path)
parser.add_argument('--download',action='store_true')
parser.add_argument('--wheels',type=Path)
parser.add_argument('--prepare-only',action='store_true')
parser.add_argument('--stage-only',action='store_true',help='With --download, stage checked wheels only')
opts=parser.parse_args()
if opts.stage_only and (not opts.download or opts.prepare_only):parser.error('Staging needs --download alone and explicit consent.')
here=opts.new_folder.resolve()
wheels=opts.wheels.absolute() if opts.wheels else None
if opts.core:
    core=opts.core.resolve()
else:
    parent=home.parent
    if parent.name=='Ashen-Bridge-0.1.0rc6':parent=parent.parent
    matches=[p for p in (parent/'Ashen Core',parent/'Ashen-Core-0.1.0rc6'/'Ashen Core') if (p/'first_shot.py').is_file()]
    if len(matches)!=1:raise SystemExit('Place Ashen Core and Ashen Bridge together, or pass --core with the verified Core 0.1.0rc6 folder. Meridian is available from Core alone.')
    core=matches[0]

pack=home/'Bridge'
if not (pack/'bridge.py').is_file() or not (core/'src/ashen_core/ordered_v1.py').is_file():
    raise SystemExit('Bridge needs the separate world pack and matching Core extension. Open Core/START_HERE.md for Meridian now. For Bridge, obtain the complete verified kit from the owner.')
if here.exists() or here.is_relative_to(home) or here.is_relative_to(core):
    raise SystemExit('Pick a new work folder outside the kit. Your earlier pictures are safe.')
if not (sys.version_info[:2]==(3,14) and sys.version_info.micro>=10 and sys.version_info.releaselevel=='final' and sys.implementation.name=='cpython' and sys.platform=='win32' and sys.maxsize>2**32 and platform.machine().lower() in ('amd64','x86_64')):
    raise SystemExit('Use Windows x64 and final 64-bit CPython 3.14.10 or later in 3.14.')
if bool(wheels)==opts.download:raise SystemExit('Choose --wheels with a local set, or --download only after consent.')
if wheels and not wheels.is_dir():raise SystemExit('Point --wheels to the verified local set.')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def plain(f):
    return f.is_file() and f.resolve()==f and f.stat().st_nlink==1 and not (f.lstat().st_file_attributes & 1024)
def tree(base):
    return {f.relative_to(base).as_posix() for f in base.rglob('*') if f.is_file()}
if not plain(home/'KIT.sha256'):raise SystemExit('Missing or linked KIT.sha256. Restore both verified archives.')
kit=set()
for line in (home/'KIT.sha256').read_text('utf8').splitlines():
    h,n=line.split('  ',1)
    p=home/n
    if n in kit or '..' in Path(n).parts or not p.is_relative_to(home) or not plain(p) or digest(p)!=h:
        raise SystemExit('Missing or changed '+n+'. Get a clean matching copy from the owner.')
    kit.add(n)
if tree(home)!=kit|{'KIT.sha256'}:raise SystemExit('Unexpected kit contents. Restore the verified Bridge folder.')
if not all(plain(core/n) for n in ('SOURCE.sha256','first_shot.py')):raise SystemExit('Restore both unlinked Core files.')
if digest(core/'SOURCE.sha256')!='509d57e097a1592ab73e073506407dfb40e8549590f1e5026e9066497c15fca3' or digest(core/'first_shot.py')!='4b58f49b5005f464f3aec349afb6019fa7eeb5f6dba49b893641e8e8d1e595b7':
    raise SystemExit('Use an unmodified Core 0.1.0rc6 source folder.')
names={line[66:] for line in (core/'SOURCE.sha256').read_text('ascii').splitlines()}
if tree(core)!=names|{'SOURCE.sha256','first_shot.py'} or not all(plain(core/n) for n in names):
    raise SystemExit('Missing, linked or unexpected Core files. Restore the verified Core folder.')
tic=time.perf_counter()
here.mkdir(parents=True,exist_ok=False)
scratch=here/'setup'
scratch.mkdir()
env=dict(os.environ,TEMP=str(scratch),TMP=str(scratch),PIP_CONFIG_FILE=os.devnull)
def run(exe,*args):
    subprocess.run([exe,'-I','-B',*args],check=True,env=env,cwd=here)
run(sys.executable,core/'first_shot.py','--verify-only')
policy=runpy.run_path(str(core/'safe_setup.py'))
policy['preflight']()
run(sys.executable,'-m','venv',here/'env')
python=here/'env/Scripts/python.exe'
pip=['-m','pip','--isolated','--no-input','--disable-pip-version-check','--no-cache-dir']
wheels,finish=policy['prepare'](here,python,[core/'windows-build.lock',core/'windows-runtime.lock',pack/'scipy.lock'],wheels,opts.download,opts.stage_only)
if opts.stage_only:
    print('Verified packages only. No film project yet.',wheels)
    sys.exit(0)
source=['--no-index','--find-links',wheels]
run(python,*pip,'install','--quiet',*source,'--only-binary=:all:','--require-hashes','-r',core/'windows-build.lock','-r',core/'windows-runtime.lock','-r',pack/'scipy.lock')
finish()
def stage(origin, dest, names):
    for n in names:
        target=dest/n
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(origin/n,target)
stage(core,scratch/'source',['first_shot.py','SOURCE.sha256']+[line[66:] for line in (core/'SOURCE.sha256').read_text().splitlines()])
run(python,*pip,'install','--quiet','--no-index','--no-build-isolation','--no-deps',scratch/'source')
run(python,*pip,'check')
finish()
doctor=json.loads(subprocess.check_output([python,'-I','-B','-m','ashen_core','doctor'],env=env,cwd=here))
if doctor.get('passed') is not True:raise SystemExit('Graphics check failed. Stop here.')
print('Graphics check:',doctor['device']['GL_RENDERER'],flush=True)
run(python,core/'test_first_shot.py')
run(python,'-m','unittest','discover','-s',core/'tests')
run(python,core/'test_ordered.py')
stage(home,here,[line[66:] for line in (home/'KIT.sha256').read_text().splitlines() if line[66:].startswith('Bridge/') or line[66:] in {'USGS_1_n44w111.xml','NOTICE','NOTICES.md','LICENSE.txt','CC-BY-4.0.txt','BRIDGE.md','AGENTS.md','WHAT_CAN_I_DO.md'}])
(here/'install.json').write_text(json.dumps(dict(python=platform.python_version(),seconds=time.perf_counter()-tic,tests=12,launcher=5,ordered=3,device=doctor["device"],kit=digest(home/'KIT.sha256')),indent=2))
if not opts.prepare_only:
    start=time.perf_counter()
    run(python,here/'Bridge/bridge.py','still','First view')
    first=here/'First view'
    check=json.loads((first/'receipt.json').read_bytes())
    if ((first/'Incomplete.html').exists() or check['denied'] or len(set(check['resources']))!=17
            or check['device']!=doctor['device'] or check['mode']!='still' or check['edit'] is not None
            or check['scene']['settings']!=json.loads((first/'settings.json').read_bytes())
            or [f['frame'] for f in check['frames']]!=[143] or len(check['frames'][0]['samples'])!=1
            or check['pins_sha256']!=digest(here/'Bridge/pins.json')):
        raise SystemExit('The internal check needs review. Keep this project separate.')
    print('Internal test complete. The film is still to come.')
print('Working folder:',here)
print('Before showing anything, verify an original full-size gate or photo with permission.')
print('Continue with',here/'BRIDGE.md')
