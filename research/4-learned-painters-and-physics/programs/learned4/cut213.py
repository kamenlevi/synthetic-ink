"""lab learned4 cut213.py: every clear letter of 0139's 213 further windows (the checker's PASS as food 13:39:04, always under MASKS_9 16cc314c), for Atra v11, this Mac only. Works along with lab realp4's download (get213.py -> FOOD/part213/<piece>_<y>_<x>.npz: a = 17 layers after the mask, t = label map not moved, p).
run   window by window as they arrive, each piece's label moved by its measured whole px (OFFSET_0139.json), else 9 up and 9 left; letters by more139.cut (lab fine's rule: median label >= 208, area >= 120), no limit a window -> DISK/LAB_LEARNED4/N139/w/<name>.npz; ends when all 213 are done or at STOPAT
join  -> N139/X.npy, META.npz in P139's form (letter, near, far1, far2)"""
import sys; AV = sys.argv[1:]; sys.path.insert(0, 'LABS/learned4/code'); import more139 as M, numpy as np, os, json, glob, time, resource, csv; H, L4 = M.H, M.L4; M.PER = 999; PART = 'DISK/prizes_renders/FOOD/part213'; OUT = 'DISK/LAB_LEARNED4/N139'; MF = 'DISK/Prizes/freegpu/lists9/MASKS_9.npz'; assert M.md5(MF) == '16cc314c0b27d08fc8a20c989219ef0c', 'masks'
CL = {l.split('\t')[0] for l in open('LABS/checks/work/out/CLOSED_0139_PIECES.tsv').read().splitlines()[1:]}; OFF = M.J(f'{H}/ink139/out/OFFSET_0139.json')['pieces']
def run(stopat='17:20'):
    os.makedirs(f'{OUT}/w', exist_ok=True); mk = np.load(MF); names = sorted(mk.files); assert len(names) == 213 and not {n.split('_')[0] for n in names} & CL, 'a closed piece in the list'; one, ndi, _ = M.tools(); t0 = time.time(); done = 0
    while True:
        todo = [n for n in names if not os.path.exists(f'{OUT}/w/{n}.npz')]; have = [n for n in todo if os.path.exists(f'{PART}/{n}.npz')]
        if not todo or time.strftime('%H:%M') > stopat: break
        if not have: time.sleep(20); continue
        for n in have:
            s, y, x = n.split('_'); z = np.load(f'{PART}/{n}.npz'); may = np.unpackbits(mk[n], axis=-1).astype(bool); mv = [int(round(OFF[s]['dy'])), int(round(OFF[s]['dx']))] if s in OFF else [9, 9]; w = dict(win=n, piece=s, move=mv); k = 6000 + names.index(n); o, why, _ = M.cut(k, w, z['t'], may, lambda want: z['a'] * want, one, ndi); f = f'{OUT}/w/{n}.npz'
            np.savez(f + '.tmp.npz', **({q: np.stack([p[q] for p in o]) for q in ('X', 'sd', 'bad', 't')} if o else {}), n=len(o), yx=np.array([p['yx'] for p in o]), area=np.array([p['area'] for p in o]), move=mv, measured=s in OFF); os.replace(f + '.tmp.npz', f); done += 1; print(n, 'letters', len(o), 'left out', why, f'{time.time() - t0:.0f} s', flush=True)
    print('ENDED', done, 'windows now,', len(glob.glob(f'{OUT}/w/*_*.npz')), 'in all', f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
def join():
    F = sorted(f for f in glob.glob(f'{OUT}/w/*.npz') if '.tmp' not in f); Z = [(os.path.basename(f)[:-4], np.load(f)) for f in F]; Z = [(n, z) for n, z in Z if int(z['n'])]; c = lambda q: np.concatenate([z[q] for _, z in Z]); r = lambda g: np.concatenate([[g(n)] * int(z['n']) for n, z in Z]); X = c('X').astype(np.uint8); np.save(f'{OUT}/X.npy', X); np.savez_compressed(f'{OUT}/META.npz', sd=c('sd'), bad=c('bad'), t=c('t'), yx=c('yx'), area=c('area'), win=r(lambda n: 'r9_0139_' + n), place=r(lambda n: n), piece=r(lambda n: n.split('_')[0])); print('JOINED', len(X), 'letters,', len(Z), 'of', len(F), 'windows hold one,', len({n.split('_')[0] for n, _ in Z}), 'pieces; X', M.md5(f'{OUT}/X.npy'), 'META', M.md5(f'{OUT}/META.npz'))
if __name__ == '__main__': dict(run=run, join=join)[AV[0]](*AV[1:])
