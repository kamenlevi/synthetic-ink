"""lab finish: the painter lab's away3d.py readings (one AWAY__<name>.npz per reader) -> one FINISH_IN.npz for finish_score.py.  Report-only tool.

INK AWAY FROM PLACE = tgtink - tgtfill (away3d.py LINES), so paste = X[tgtink], seam = X[tgtfill]; GLASS33 rank scores, as away3d writes them.
Letters = away3d's 'letter' (row index in its spots file), place = 'comp', cls = 'b', scroll = 'sample' (away3d's yard keeps sample == scroll).
seen = False: away3d itself refuses a window in a reader's training list (the test rules section 2 'unchanged'); the flag is carried as that check, not re-made.
It never imports away3d (heavy imports); it reads VER from away3d.py's text and refuses if the order changed.


  SEAL.json = away3d's seal ({'weights': {name: md5}, 'dry': bool, ...}); ARM = the arm in the names ('XS' for paint, 'RP' for real ink).
  MAP.json = {letter id: value} for the test rules's optional lines (source: 'LIST_ea1' / 'cross-half'; target_kind: 'same' / 'other').
"""
import argparse, ast, hashlib, json, os, re, sys
import numpy as np
AWAY = 'LABS/first_painters/code/proxy4/next/away3d.py'
VER = ('own', 'target', 'ownfill', 'tgtfill', 'tgtink')
def stop(x): sys.exit('REFUSED: ' + x)
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def ver_of(path):
    m = re.search(r"VER = (\([^)]*\))", open(path).read()); m or stop(f'no VER in {path}'); return tuple(ast.literal_eval(m.group(1)))
def group(spec):
    try: out, seal, arm = spec.split(':')
    except ValueError: stop(f'{spec}: give OUTDIR:SEAL.json:ARM')
    Z = json.load(open(seal)); names = sorted(n for n in Z['weights'] if n.split('__')[1] == arm); names or stop(f'no {arm} reader in {seal}'); rows = []
    for n in names:
        z = np.load(f'{out}/AWAY__{n}.npz', allow_pickle=False); e = json.loads(str(z['meta']))
        e['weights'] == Z['weights'][n] or stop(f'{n}: score of another weight'); bool(e['dry']) == bool(Z['dry']) or stop(f'{n}: dry flag differs from its seal')
        rows.append(dict(name=n, key=f"{n.split('__')[2]}:{n.split('__')[3] if len(n.split('__')) > 3 else '0'}", X=z['X'].astype(float), letter=z['letter'].astype(int), b=z['b'].astype(int), comp=z['comp'].astype(str), sample=z['sample'].astype(str), meta=e, file=md5f(f'{out}/AWAY__{n}.npz')))
    return rows, dict(seal=seal, seal_md5=md5f(seal), dry=bool(Z['dry']), out=out)
def main(a):
    v = ver_of(a.away); v == VER or stop(f'away3d VER is {v}, not {VER}: the paste / seam rows moved'); iT, iF = VER.index('tgtink'), VER.index('tgtfill')
    P, sP = group(a.P); R, sR = group(a.R); spots = {r['meta']['spots'] for r in P + R}; len(spots) == 1 or stop(f'P and R read on different spot files {spots}: letter ids would not match')
    info = {}
    for r in P + R:
        for i, l in enumerate(r['letter']):
            t = (r['b'][i], r['comp'][i], r['sample'][i]); info.setdefault(int(l), t) == t or stop(f'letter {l}: class / place / scroll differ between readers')
    ids = sorted(info); col = {l: j for j, l in enumerate(ids)}; L = len(ids); out = {}
    for g, rows in (('P', P), ('R', R)):
        keys = [r['key'] for r in rows]; len(set(keys)) == len(keys) or stop(f'{g}: two readers share a cell:seed key')
        pa, se = np.full((len(rows), L), np.nan), np.full((len(rows), L), np.nan)
        for k, r in enumerate(rows):
            c = [col[int(l)] for l in r['letter']]; pa[k, c], se[k, c] = r['X'][iT], r['X'][iF]
        out |= {f'{g}_key': np.array(keys), f'{g}_paste': pa, f'{g}_seam': se, f'{g}_seen': np.zeros((len(rows), L), bool)}
    sid = next(iter(spots))[:8]; lid = np.array([f'{sid}:{l}' for l in ids])
    out |= dict(letter=lid, cls=np.array([info[l][0] for l in ids]), place=np.array([info[l][1] for l in ids]), scroll=np.array([info[l][2] for l in ids]))
    for nm, mp in (('source', a.source), ('target_kind', a.target_kind)):
        if mp:
            M = json.load(open(mp)); miss = [l for l in ids if str(l) not in M]; miss and stop(f'{nm}: no value for letters {miss[:5]}'); out[nm] = np.array([str(M[str(l)]) for l in ids])
    meta = dict(family='3D (away3d.py readings)', producer='away_to_finish.py', code=md5f(os.path.abspath(__file__)), away3d=md5f(a.away), m_px=int(a.m_px), spots=next(iter(spots)), dry=sP['dry'] or sR['dry'],
                P=dict(group=sP, files={r['name']: r['file'] for r in P}, weights={r['name']: r['meta']['weights'] for r in P}, scorer=sorted({r['meta']['scorer'] for r in P})),
                R=dict(group=sR, files={r['name']: r['file'] for r in R}, weights={r['name']: r['meta']['weights'] for r in R}, scorer=sorted({r['meta']['scorer'] for r in R})),
                seen='all False: away3d refuses a window in a reader training list (its own check, not re-made here)', line='INK AWAY FROM PLACE = tgtink - tgtfill')
    np.savez(a.out, meta=json.dumps(meta), **out); print(f'wrote {a.out}: {L} letters, P {len(P)} readers, R {len(R)} readers, spots {sid}, dry {meta["dry"]}, md5 {md5f(a.out)}')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--m-px', required=True, type=int); p.add_argument('--P', required=True); p.add_argument('--R', required=True); p.add_argument('--away', default=AWAY)
    p.add_argument('--source'); p.add_argument('--target-kind'); main(p.parse_args())
