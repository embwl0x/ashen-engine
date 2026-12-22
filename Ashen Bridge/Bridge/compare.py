"""Offline inspection of two completed Bridge takes. No external services."""
from pathlib import Path
import argparse, json, sys, os
from urllib.parse import quote
from html import escape
base=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('original')
parser.add_argument('lower',nargs='?')
parser.add_argument('page',nargs='?')
parser.add_argument('--solo',action='store_true',help='Create a native-size copy of one audited full flight')
args=parser.parse_args()
def safe(name):
    if Path(name).name!=name or name in ('','..','.') or ':' in name:
        raise SystemExit('Give a single name in the work folder.')
    f=base/name
    if f.resolve()!=f:raise SystemExit('Choose local, unlinked takes.')
    return f
if args.solo:
    if args.lower or args.page:parser.error('Give one full flight for --solo.')
else:
    if not args.lower or not args.page:parser.error('Give two takes and a new HTML page.')
    page=safe(args.page)
    if page.exists() or page.suffix.lower()!='.html':raise SystemExit('Choose a new .html name. Your older comparisons are safe.')
def plain(p):
    return p.resolve()==p and p.is_file() and p.stat().st_nlink==1 and not (p.lstat().st_file_attributes&1024)

def incomplete(name,reason):
    raise SystemExit(f'{name} is incomplete. {reason} Keep it out of comparisons. Check the failed step and retry under a fresh take name. Do not bypass the audit.')

def read(name):
    d=safe(name)
    if os.path.lexists(d/'Incomplete.html'):incomplete(name,'The audit did not complete.')
    if not all(plain(d/p) for p in ('receipt.json','settings.json')):
        incomplete(name,'Missing or linked receipt or saved settings.')
    try:
        r=json.loads((d/'receipt.json').read_bytes())
        s=json.loads((d/'settings.json').read_bytes())
        if (r['denied']!=[] or len(r['resources'])!=17 or set(r['resources'])!=resources or r['scene']['settings']!=s or
                r['pins_sha256']!=hashlib.sha256(pins.read_bytes()).hexdigest() or
                r['kit']!=expected['kit'] or r['manifest']!=expected['manifest']):
            incomplete(name,'Check the resource audit, kit and settings.')
        frames=[i['frame'] for i in r['frames']]
        required={'still':[143],'photo':[143],'preview':list(range(0,240,5)),'full':list(range(240)),
                  'gate':[0,143,239],'crossing':list(range(122,182))}[r['mode']]
        samples=1 if r['mode'] in ('still','preview') else 8
        if (frames!=required or r['fps']!=(6 if r['mode']=='preview' else 30) or
            any(len(i['samples'])!=samples or i['png']!=f'F{i["frame"]:03}.png' for i in r['frames'])):
            incomplete(name,'The frame list or sample count is wrong.')
        paths=[d/f'F{k:03}.png' for k in frames]
        if set(d.glob('F*.png'))!=set(paths) or not all(plain(p) for p in paths):
            incomplete(name,'Check for extra, missing or linked pictures.')
        for file in paths:
            with Image.open(file) as image:
                if image.format!='PNG' or image.size!=((640,360) if samples==1 else (1920,1080)):
                    incomplete(name,'Unexpected picture format or size.')
                image.verify()
        return r,s,frames,paths
    except (ValueError,OSError,TypeError,KeyError,IndexError,AttributeError,SyntaxError):
        incomplete(name,'Unreadable pictures, receipt or settings.')

import hashlib
from PIL import Image
pins=Path(__file__).resolve().with_name('pins.json')
if not plain(pins):
    raise SystemExit('Use a complete matching kit.')
expected=json.loads(pins.read_bytes())
resources={n.removeprefix('reach/') for n in expected['files'] if n.startswith('reach/') and n.endswith(('.frag','.vert','.tif','.png'))}
if len(resources)!=17:raise SystemExit('Restore the complete verified kit.')
for name in ('compare.py','watch.py'):
    p=pins.with_name(name)
    if not plain(p) or hashlib.sha256(p.read_bytes()).hexdigest()!=expected['files'][name]:
        raise SystemExit('Restore the unmodified comparison scripts.')
sys.path.insert(0,str(pins.parent))
from watch import header,player,movie
a,x,keys,left=read(args.original)
if args.solo:
    if a['mode']!='full' or len(keys)!=240 or not a['device'].get('GL_RENDERER'):
        raise SystemExit('Use an audited full flight only.')
    result=movie(base,[(p,) for p in left],30,(1920,1080))
    if not result or not plain(base/result):
        raise SystemExit('Viewing copy failed. Keep the PNGs and retry only the conversion.')
    print('Play my film:',base/result)
    sys.exit(0)
b,y,other,right=read(args.lower)
if keys!=other or any(a[k]!=b[k] for k in ('fps','kit','pins_sha256','mode','device')):
    raise SystemExit('Choose the same device, mode and frame range from the same kit.')
if x['lower_metres']!=0 or y['lower_metres']<=0 or x|{'lower_metres':y['lower_metres']}!=y:
    raise SystemExit('Choose the original first and a camera-only lower take second.')
if a['mode']=='gate':
    raise SystemExit('Use matching full flights for playback.')
parts=[header('Through the arch','COMPARISON · smaller views'),player(base,list(zip(left,right)),keys,a['fps'],
       ['Original',f'Lower · {y["lower_metres"]:g} m'],True),'<footer><div class="grid">']
for name in [args.original,args.lower]:
    folder=quote(name,safe='')
    link=f' · <a href="{folder}/View.html">Single take</a>' if plain(base/name/'View.html') else ''
    parts.append(f'<p>{escape(name)} · <a href="{folder}/settings.json">Saved settings</a>{link}</p>')
parts.append('</div><p><a href="Bridge/Lower.json">Editable lower preset</a> · <a href="Bridge/Original.json">Original preset</a> · <a href="WHAT_CAN_I_DO.md">Film credits</a></p>')
parts.append('<p>Continue from a new copy of your chosen take’s settings.json. To restore the original, render a fresh take without --edit. Rewinding does not undo an edit.</p></footer></body></html>')
with page.open('x',encoding='utf8') as f:f.write(''.join(parts))
print('Open',page)
