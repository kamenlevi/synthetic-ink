"""mk_ftr.py: makes ftr.py from the painter lab's ft2.py 64b7c066 (not changed). Two changes, both in the loss only; every crop, seed, step and learning rate stays.
(1) stream DVA4 trains four arms on the SAME batches: DVA4.BASE (today's loss), DVA4.TWIN, DVA4.NONE, DVA4.PUB (only the 16 public crops, = no paint; the reference in the same run).
(2) DVA4.TWIN: in each batch the blank px of the painted pairs together weigh as much as their ink px (they are the same px, so each push is matched by its twin). DVA4.NONE: the painted pairs' labels are all 255, so the reader's batch norm sees Paris 4 papyrus and paint but no label teaches from them."""
import hashlib, os
F='LABS/first_painters/loop/ft/ft2.py'; s=open(F).read(); assert hashlib.md5(s.encode()).hexdigest()=='64b7c066b5PLACE_A721db87920fc3486c38'
def rep(a,b): global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
rep("SRC = {'PUB_A'", "STREAMS['DVA4'] = ('P4A', {'DVA4.' + x: (list(range(16 if x == 'PUB' else 32)), None if x == 'PUB' else STREAMS['DVA4'][1]['DVA4'][1]) for x in ('BASE', 'TWIN', 'NONE', 'PUB')})\nSRC = {'PUB_A'")
rep("def limit(a): return ALLOW if a in DIVERSE else 0","def limit(a): return ALLOW if a.split('.')[0] in DIVERSE else 0")
rep("ink, bl = (yy == 1).float(), (yy == 0).float(); l = F.binary","ink, bl = (yy == 1).float(), (yy == 0).float(); ink, bl = weigh(a, ink, bl); l = F.binary")
rep("def limit(a)","""def weigh(a, ink, bl):
    \"\"\"slots 0-15 = the public crops, 16-31 = the painted pairs\"\"\"
    if a.endswith('.NONE'): ink, bl = ink.clone(), bl.clone(); ink[16:] = 0; bl[16:] = 0
    if a.endswith('.TWIN'): bl = bl.clone(); w = bl[:16].sum() / ink[:16].sum().clamp(min=1); bl[16:] *= w          # then painted ink / all ink = twin blank / all blank
    return ink, bl
def limit(a)""")
open('ftr.py','w').write(s); print('ftr.py',hashlib.md5(s.encode()).hexdigest())
