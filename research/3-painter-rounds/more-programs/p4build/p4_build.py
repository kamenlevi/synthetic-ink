"""lab p4build step 3d: BUILD the Paris4 windows into a pack-format store (no letters, no count).
For each segment whose ALIGN_<seg>.json says PASS: every resampled window with papyrus >= 50 % is eligible if its teacher crop has t >= 128 on >= 0.5 % of px
(the pack's window rule, READERWORK8 fetch_train; SPLIT_RULE.md 5.3). Eligibility is per window and never looks at the half. Half = P4A if (i + j) even, else P4B (SPLIT_RULE 3).
Writes DISK/paris4_places/build/pack/{sv_0.npy (N,17,1024,1024), t_0.npy (N,1024,1024), pap_0.npy (N,1024,128 packed)} and p4build/BUILD.json
(per window: seg, i, j, y0, x0, half, place, store index, md5_sv17, md5_t, chunks, not_downloaded, label md5s, teacher md5s, profile). (248) rebuild: candidates are only the grid windows that run 1's resample touched (old/RESAMPLE_<seg>_run1.json), which the --touched fill made full-CT; windows newly touched by the fill chunks are partial and stay out. Also miss_0.npy (N,1024,128 packed: px whose CT chunk is not on disk), per window md5_miss.
"""
import sys, os, json, hashlib, time
import numpy as np
T9 = 'DISK/paris4_places'; HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f'{T9}/build/pack'
def md5b(b): return hashlib.md5(b).hexdigest()
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def main():
    segs = sys.argv[1:]; os.makedirs(OUT, exist_ok=True); W = []; skipped = {}
    for s in segs:
        A = json.load(open(f'{HERE}/ALIGN_{s}.json'))
        if A.get('result') != 'PASS': skipped[s] = f"ALIGN {A.get('result')}"; continue
        RS = json.load(open(f'{HERE}/RESAMPLE_{s}.json')); TJ = json.load(open(f'{HERE}/TEACHER_{s}.json'))
        assert md5f(f'{T9}/build/{s}/teacher_9362.npy') == TJ['md5_teacher_9362'] == A['teacher_9362_md5'], s
        T = np.load(f'{T9}/build/{s}/teacher_9362.npy', mmap_mode='r')
        R1 = f'{HERE}/old/RESAMPLE_{s}_run1.json'; C1 = set(json.load(open(R1))['windows']) if os.path.exists(R1) else None     # (248) rebuild: candidates = the grid windows run 1 touched (all full-CT after the --touched fill)
        for key, w in sorted(RS['windows'].items(), key=lambda kv: (kv[1]['i'], kv[1]['j'])):
            if not w['kept'] or (C1 is not None and key not in C1): continue
            t = np.ascontiguousarray(T[w['y0']:w['y0'] + 1024, w['x0']:w['x0'] + 1024]); ink = float((t >= 128).mean())
            if ink < .005: continue
            n = f"P4_{s}_{w['i']}_{w['j']}"; W.append(dict(win=n, seg=s, sample='PHercParis4', i=w['i'], j=w['j'], y0=w['y0'], x0=w['x0'], half='P4A' if (w['i'] + w['j']) % 2 == 0 else 'P4B',
                     place=n, pap=w['pap'], teacher_ink=ink, not_downloaded=w['not_downloaded'], chunks=w['chunks'], md5_sv17=w['md5_sv17'], md5_pap=w['md5_pap'], md5_miss=w['md5_miss'], md5_t=md5b(t.tobytes()),
                     labels=RS['labels'], teacher_tif_md5=TJ['md5'], teacher_9362_md5=TJ['md5_teacher_9362'], resample_code=RS['code'], teacher_code=TJ['code'], align_code=A['code'], prof28=w['prof28']))
    N = len(W); assert N, 'no window'
    sv = np.lib.format.open_memmap(f'{OUT}/sv_0.npy', 'w+', np.uint8, (N, 17, 1024, 1024)); tt = np.empty((N, 1024, 1024), np.uint8); pp = np.empty((N, 1024, 128), np.uint8); mm = np.empty((N, 1024, 128), np.uint8)
    for k, w in enumerate(W):
        d = f"{T9}/build/{w['seg']}/{w['win']}"; a = np.load(f'{d}_sv.npy'); assert md5b(a.tobytes()) == w['md5_sv17'], w['win']; sv[k] = a
        T = np.load(f"{T9}/build/{w['seg']}/teacher_9362.npy", mmap_mode='r'); tt[k] = T[w['y0']:w['y0'] + 1024, w['x0']:w['x0'] + 1024]; assert md5b(tt[k].tobytes()) == w['md5_t']
        pp[k] = np.load(f'{d}_pap.npy'); mm[k] = np.load(f'{d}_miss.npy'); assert hashlib.md5(np.unpackbits(mm[k], axis=-1).astype(bool).tobytes()).hexdigest() == w['md5_miss'], w['win']; w['index'] = k
    sv.flush(); del sv; np.save(f'{OUT}/t_0.npy', tt); np.save(f'{OUT}/pap_0.npy', pp); np.save(f'{OUT}/miss_0.npy', mm)
    files = {f: dict(md5=md5f(f'{OUT}/{f}'), bytes=os.path.getsize(f'{OUT}/{f}')) for f in ('sv_0.npy', 't_0.npy', 'pap_0.npy', 'miss_0.npy')}
    J = dict(code=md5f(os.path.abspath(__file__)), segments=segs, skipped=skipped, files=files, windows=W, when=time.strftime('%F %T'))
    json.dump(J, open(f'{HERE}/BUILD.json', 'w'), indent=1); print('BUILD', N, 'windows from', len(segs) - len(skipped), 'segments; skipped', skipped, 'BUILD.json', md5f(f'{HERE}/BUILD.json'))
if __name__ == '__main__': main()
