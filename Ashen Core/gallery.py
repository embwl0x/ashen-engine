"""Put the last completed edit first and keep every take accessible."""
from pathlib import Path
from html import escape
from urllib.parse import quote
import json
import sys
import os
import tempfile
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from watch import header, player, movie


def local(p):
    return p.is_file() and p.resolve()==p and p.is_relative_to(ROOT)


def url(p):
    return quote(p.relative_to(ROOT).as_posix())


def link(p, label):
    return f'<a href="{url(p)}">{escape(label)}</a>' if local(p) else ''


def figure(p, label, note='', lazy=True):
    load = 'lazy' if lazy else 'eager'
    return (f'<figure><a href="{url(p)}"><img loading="{load}" alt="{escape(label)}" src="{url(p)}"></a>'
            f'<figcaption>{link(p,label)} {note}</figcaption></figure>')


def difference(a,b):
    try:
        with Image.open(a) as first, Image.open(b) as second:
            if first.size != second.size:
                return "different sizes"
            n = np.any(np.asarray(first.convert("RGB")) != np.asarray(second.convert("RGB")), axis=2).sum()
        return f"{n:,} changed pixels" if n else "unchanged pixels"
    except OSError:
        return "Check the saved pictures"


def sheet():
    entries = sorted((p for p in ROOT.glob('*/checks.json') if local(p)),key=lambda p:p.stat().st_mtime_ns)
    films, cards, warnings, last = [], [], [], {}
    for p in entries:
        folder=p.parent
        try:
            data=json.loads(p.read_bytes())
            renderer=escape(str(data['device']['GL_RENDERER']))
            mode=data['mode']
            if mode not in ('take','film','scene','studies'):
                continue
        except (OSError,ValueError,KeyError,TypeError):
            warnings.append(escape(folder.name)+' · Unreadable checks.')
            continue
        name=escape(folder.name)
        card=[f'<section><h2>{name}</h2><p>{renderer}</p>']
        card.append(' &nbsp; '.join(link(folder/n, 'Saved '+n) for n in ['shot.py','scene.py','checks.json']))
        card.append('<div class="grid">')
        for stem in ('original','lower','portrait','scene','arch-high','arch-low','sun-west',
                     'sun-east','bare','copper','lapis','morning'):
            file=folder/(stem+'.png')
            if local(file):
                note=''
                if (mode,stem) in last:
                    prev=last[mode,stem]
                    note=' · '+difference(prev,file)+' vs '+link(prev,prev.parent.name)
                last[mode,stem]=file
                card.append(figure(file,file.name,note))
        card.append('</div>')
        frames=sorted(f for f in (folder/'motion').glob('frame_*.png') if local(f))
        if mode=='film' or (mode=='scene' and data.get('distinct_frames')):
            count=120 if mode=='film' else 96
            if (data.get('distinct_frames')==count and data.get('fps')==24 and data.get('start')==0
                    and [f.name for f in frames]==[f'frame_{i:06}.png' for i in range(count)]
                    and local(folder/('shot.py' if mode=='film' else 'scene.py'))):
                try:
                    for image in frames:
                        with Image.open(image) as im:
                            if im.format != "PNG" or im.size != (1280,720):
                                raise ValueError("Wrong native frame")
                            im.verify()
                except (OSError,ValueError,SyntaxError):
                    warnings.append(name+' · Check the original pictures before playback.')
                else:
                    films.append((folder,frames))
            else:
                warnings.append(name+' · Incomplete film excluded. Keep it and retry under a fresh name.')
            card.append('<details><summary>Saved pictures · '+str(len(frames))+'</summary>'+
                        ' · '.join(link(f,f.name) for f in frames)+'</details>')
        elif frames:
            card.append('<details><summary>Technical camera checks</summary><div class="strip">'+
                        ''.join(figure(f,str(i+1)) for i,f in enumerate(frames))+'</div></details>')
        cards.append(''.join(card)+'</section>')
    intro=[]
    if films:
        latest=films[-1]
        first=next((x for x in films if x[0].name=='First film' and len(x[1])==len(latest[1])),None)
        group=[first,latest] if first and first!=latest else [latest]
        title='Meridian House' if len(latest[1])==120 else latest[0].name
        intro.append(header(title,'MY FILM'))
        for folder,seq in reversed(films):
            native=movie(ROOT,[(f,) for f in seq],24,(1280,720))
            if native:
                intro.append('<article>'+link(ROOT/native,'Play my film')+' · '+escape(folder.name)+
                             ' · 1280 × 720 · silent</article>')
                print('Solo:',folder.name,ROOT/native,flush=True)
            else:
                intro.append('<article>Viewing copy unavailable. Keep the pictures and retry the gallery.</article>')
        if len(group)>1:
            intro.append('<p>Comparison only · smaller views. Open each film above for full size.</p>')
        intro.append(player(ROOT,list(zip(*(x[1] for x in group))),list(range(len(latest[1]))),24,
                            [x[0].name for x in group]))
        intro.append('<article><p>Saved settings &nbsp; '+' · '.join(link(d/('shot.py' if len(seq)==120 else 'scene.py'),d.name)
                     for d,seq in group)+'</p></article>')
    else:
        intro.append(header('Your first pictures' if cards else 'Your working folder','MERIDIAN HOUSE'))
        if cards:
            intro.append('<article>Your pictures are saved. When you are ready for a film, continue in this folder.<p><b>Read START_HERE.md. Ask before making the original. Show it alone and wait for my direction.</b></p></article>')
        else:
            intro.append('<article>No completed take yet. Ask your assistant to check setup.</article>')
    if warnings:
        intro.append('<article>'+' '.join(warnings)+'</article>')
    a,b=[ROOT/t/'portrait.png' for t in ('Take 1','Take 2')]
    if local(a) and local(b):
        intro.append('<section><h2>Two saved portraits</h2><p>'+difference(a,b)+
                     ' · Open either portrait at full size.</p><div class="grid">'+
                     figure(a,'Take 1')+figure(b,'Take 2')+'</div></section>')
    intro.append('<article>Watch first. How did it feel? Ask for another change whenever you like. '+link(ROOT/'START_HERE.md','Continue directing')+'</article>')
    intro.append('<article><p>Edit a working copy &nbsp; '+link(ROOT/'shot.py','shot.py')+' · '+
                 link(ROOT/'scene.py','scene.py')+' · '+link(ROOT/'source/WHAT_CAN_I_DO.md','Film credits')+'</p>')
    if local(ROOT/'Take 1/shot.py'):
        intro.append('<p>Restore the original by saving pending edits elsewhere, copying '+
                     link(ROOT/'Take 1/shot.py','Take 1/shot.py')+
                     ' over the working shot.py, then rendering under a fresh name. Rewind only restarts playback.</p>')
    return ''.join(intro+['</article>']+cards[::-1]+['</body></html>'])


def build():
    content=sheet().encode('utf8')
    dest=ROOT/'Gallery.html'
    with tempfile.NamedTemporaryFile(dir=ROOT,suffix='.tmp',delete=False) as tmp:
        tmp.write(content)
    try:
        os.replace(tmp.name,dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print(dest)


if __name__=='__main__':
    build()
