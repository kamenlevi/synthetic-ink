"""loop/seta_table.py: EVERY SCORE FILE OF MINE THAT NAMES SET A's PAPYRUS (the judge 22 Dec 11:17:43). Names, dates, md5s; no score is printed or kept.
Set A's names come from kit_P4A's MANIFEST_V5.json (half P4B's 178 windows; odd by md5(place + 'V4FIT')). For every npz under the folders below only TEXT fields are opened
and searched for names of half P4B's windows and places. Score parts name no place: they carry the counts of their letter list; 178 windows = the whole of half P4B.
It refuses unless four readers known to be scored there are found and DVA4 (other half) is not. Output: one row a file: how many odd and even windows / places of half P4B it names."""
import os, sys, re, json, glob, hashlib, zipfile, time
import numpy as np
F = 'LABS/first_painters/'; K = f'{F}/data/teach/paris4/kits/kit_P4A/MANIFEST_V5.json'
even = lambda p: int(hashlib.md5((p + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
W = json.load(open(K))['windows']; win = {w['win']: even(w['comp']) for w in W}; plc = {w['comp']: even(w['comp']) for w in W}
assert len(W) == 178 and sum(not e for e in win.values()) == 75, 'kit is not the one counted'
tok = re.compile(r'[A-Za-z0-9_.\-]+'); md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def texts(f):
    with zipfile.ZipFile(f) as z:
        for n in z.namelist():
            if not n.endswith('.npy'): continue
            with z.open(n) as h:
                v = np.lib.format.read_magic(h); sh, fo, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(h)
            if dt.kind in 'US': yield n[:-4]
def look(f):
    with np.load(f, allow_pickle=False) as z:
        seen = set(); info = {}
        for k in list(texts(f)):
            a = z[k]
            if a.ndim == 0 and k in ('names', 'weight', 'when', 'code', 'half'): info[k] = str(a)
            for s in (a.ravel().tolist()): seen.update(tok.findall(s))
        if 'names' in z.files and 'names' not in info and z['names'].dtype.kind == 'U': info['names'] = ' '.join(z['names'].ravel().tolist())[:400]
        L = json.loads(str(z['letters'])) if 'letters' in z.files and z['letters'].dtype.kind == 'U' and z['letters'].ndim == 0 and str(z['letters']).startswith('{') else {}
        info['list'] = ' '.join(f'{k}={L[k]}' for k in ('windows', 'kept', 'places') if k in L); info['whole_half'] = L.get('windows') == 178
        info['lengths'] = sorted({n for k in z.files for n in (z[k].shape if z[k].dtype.kind != 'O' else ()) if n in (1542, 1942, 630, 626, 1139)}) if os.path.getsize(f) < 5e7 else []
    c = lambda d, e: sum(1 for x in seen if x in d and d[x] == e)
    return dict(win_odd=c(win, False), win_even=c(win, True), place_odd=c(plc, False), place_even=c(plc, True), **info)
if __name__ == '__main__':
    fs = [f for d in ('data/teach/paris4', 'loop') for f in glob.glob(f'{F}/{d}/**/*.npz', recursive=True) if not any(x in f for x in ('/prep0211/', '/kits/', '/loop/paint/', '/LIST_ec5', '/LIST_153', 'LIST_070'))]
    rows, bad, none = [], [], 0
    for f in sorted(set(fs)):
        if os.path.getsize(f) > 400e6: bad.append((f[len(F) + 1:], 'over 400 MB, not opened')); continue
        try: r = look(f)
        except Exception as e: bad.append((f[len(F) + 1:], type(e).__name__)); continue
        if not (r['whole_half'] or r['lengths'] or any(r[k] for k in ('win_odd', 'win_even', 'place_odd', 'place_even'))): none += 1; continue
        rows.append(dict(file=f[len(F) + 1:], md5=md5(f), filetime=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(f))), **r))
    json.dump(dict(made=time.strftime('%F %T'), code=md5(os.path.abspath(__file__)), kit=md5(K), files=len(fs), none=none, not_read=bad, rows=rows), open(f'{F}/loop/LIST_ce9.json', 'w'), indent=0)
    A = [r for r in rows if r['win_odd'] or r['place_odd'] or r['whole_half']]
    for n in ('T3__BSL4__0B__s511', 'T3__DVB4__0B__s512', 'T3__FU5__0B__s513', 'T3__CMOST__0B__s511'): assert any(n in r.get('names', '') and r['whole_half'] for r in A), f'KNOWN CASE {n} NOT FOUND: the scan is blind'
    assert not any('T3__DVA4__0B' in r.get('names', '') and r['whole_half'] for r in A), 'a reader of the other half is flagged'
    print('KNOWN CASES FOUND;', len(fs), 'files;', none, 'nothing of half P4B;', len(rows), 'something;', len(A), 'with set A in it; not read', len(bad), bad[:12])
    for r in sorted(rows, key=lambda r: (r not in A, r.get('when', r['filetime']))): print('A' if r in A else '-', r['win_odd'], r['win_even'], r['place_odd'], r['place_even'], r['list'], r['lengths'] or '', r.get('when', 'file ' + r['filetime'])[-19:], r.get('names', '')[:44], r['md5'][:8], '|', r['file'])
