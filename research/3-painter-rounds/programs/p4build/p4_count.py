"""lab p4build step 4: the COUNT. Run only after PROXIMITY.json says 'RULE RUN' and the checker has checked the split rule.
Pack format for read_mix.letters (cd485b4b, imported read-only, unchanged; CELL set from outside as routeb_count e2d66ada does):
MANIFEST_V5.json (every BUILD window, fold 0, part 'train', comp = place; places fused by PROXIMITY share one comp), STORES.json, SPLIT_P4.json (cells P4A / P4B, SPLIT_RULE 7),
SHARES_P4.json (rows = every window, dropped = PROXIMITY's dropped windows). Then guard-band letters (any K px in a window's outer 8 px) are dropped from both halves (SPLIT_RULE 6).
Faint share per segment = faint / all cg5 components >= 100 px whose K on papyrus is >= 100 px, over the segment's built windows (beside the counts, TEACHER.md 2).
Writes p4build/COUNT_P4.json, PLACES_P4.tsv (per-place provenance) and PLACES_P4_letters.npz. (248) rebuild, filed in the test rules before the rebuild: a letter touching missing CT (miss_0.npy) or within 8 px of it (Euclidean distance <= 8) is dropped from both halves, after the guard-band test, and counted apart.
"""
import sys, os, json, hashlib, collections, time
import numpy as np, cv2
N = 'LABS/first_painters/code/proxy4/next'; sys.path.insert(0, N); import read_mix as R
T9 = 'DISK/paris4_places'; HERE = os.path.dirname(os.path.abspath(__file__)); PACK = f'{T9}/build/pack'
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
assert md5f(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb'
def main():
    B = json.load(open(f'{HERE}/BUILD.json')); X = json.load(open(f'{HERE}/PROXIMITY.json')); assert X['result'] == 'RULE RUN' and X['build'] == md5f(f'{HERE}/BUILD.json'), 'proximity not run on this build'
    for f, v in B['files'].items(): assert md5f(f'{PACK}/{f}') == v['md5'], f
    MISS = np.load(f'{PACK}/miss_0.npy', mmap_mode='r')                                                       # (248): px whose CT chunk is not on disk
    ws = B['windows']; comp = {w['win']: w['place'] for w in ws}
    for a, b in X['fused']:                                                                                    # union of fused places
        ca, cb = comp[a], comp[b]
        for k in comp:
            if comp[k] == cb: comp[k] = ca
    json.dump(dict(what='Paris4 build windows (lab p4build), pack format for read_mix.letters; public PHercParis4 data, CC BY-NC 4.0', layers=[6, 23], inner={},
                   windows=[dict(win=w['win'], seg=w['seg'], sample='PHercParis4', y0=w['y0'], x0=w['x0'], src='P4', labels='teacher PLACE', fold=0, part='train', comp=comp[w['win']], mask=[],
                                 md5_sv17=w['md5_sv17'], md5_t=w['md5_t']) for w in ws]), open(f'{PACK}/MANIFEST_V5.json', 'w'), indent=1)
    json.dump(dict(stores={w['win']: ['0', w['index']] for w in ws}, files=B['files']), open(f'{PACK}/STORES.json', 'w'), indent=1)
    cells = {c: dict(test=[w['win'] for w in ws if w['half'] == c], train=[w['win'] for w in ws if w['half'] != c]) for c in ('P4A', 'P4B')}
    json.dump(dict(rule='SPLIT_RULE.md e2353b5e', cells=cells), open(f'{HERE}/SPLIT_P4.json', 'w'), indent=1)
    json.dump(dict(rows={w['win']: {} for w in ws}, dropped=X['dropped'], rule='PROXIMITY_RULE.md 0de18190'), open(f'{HERE}/SHARES_P4.json', 'w'), indent=1)
    out = dict(code=dict(count=md5f(os.path.abspath(__file__)), read_mix=md5f(R.__file__), build=md5f(f'{HERE}/BUILD.json'), proximity=md5f(f'{HERE}/PROXIMITY.json'),
                         manifest=md5f(f'{PACK}/MANIFEST_V5.json'), split=md5f(f'{HERE}/SPLIT_P4.json'), shares=md5f(f'{HERE}/SHARES_P4.json')), cells={}, segments={})
    W = {w['win']: w for w in ws}; rows = []; LT = {}
    for c in ('P4A', 'P4B'):
        R.CELL = c; P, L, C = R.letters(PACK, f'{HERE}/SPLIT_P4.json', f'{HERE}/SHARES_P4.json', False); keep, guard, gwin, mdrop, mwin = [], collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
        for e in L:
            ys, xs = np.nonzero(e['k']); ys, xs = ys + e['own'][0], xs + e['own'][1]
            if ys.min() < 8 or ys.max() > 1015 or xs.min() < 8 or xs.max() > 1015: guard[W[e['n']]['seg']] += 1; gwin[e['n']] += 1; continue
            m = np.unpackbits(MISS[W[e['n']]['index']], axis=-1).astype(bool)                                          # (248) filed: touching missing data or within 8 px of it -> dropped
            if m.any() and (cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[ys, xs] <= 8).any(): mdrop[W[e['n']]['seg']] += 1; mwin[e['n']] += 1; continue
            keep.append(e)
        pl = collections.defaultdict(list)
        for e in keep: pl[e['place']].append(e)
        out['cells'][c] = dict(read_mix_counts=C, guard_dropped=sum(guard.values()), missing_dropped=sum(mdrop.values()), letters=len(keep), places=len(pl))
        for s in sorted({w['seg'] for w in ws}):
            sp = {p for p, es in pl.items() if W[es[0]['n']]['seg'] == s}; d = out['segments'].setdefault(s, {})
            d[c] = dict(places=len(sp), letters=sum(len(pl[p]) for p in sp), guard_dropped=guard[s], missing_dropped=mdrop[s], windows_test=len([w for w in cells[c]['test'] if W[w]['seg'] == s and w not in X['dropped']]))
        for p, es in sorted(pl.items()):
            wn = sorted({e['n'] for e in es})
            for n in wn:
                w = W[n]; rows.append(dict(place=p, half=c, seg=w['seg'], win=n, i=w['i'], j=w['j'], y0=w['y0'], x0=w['x0'], letters=sum(e['n'] == n for e in es), md5_sv17=w['md5_sv17'], md5_t=w['md5_t'],
                                           teacher_tif_md5=w['teacher_tif_md5'], label_md5=json.dumps(w['labels']), ct_chunks_md5=hashlib.md5(json.dumps(w['chunks'], sort_keys=True).encode()).hexdigest(),
                                           n_chunks=len(w['chunks']), not_downloaded=round(w['not_downloaded'], 4), guard_dropped_in_window=gwin[n], missing_dropped_in_window=mwin[n]))
        LT[c] = [dict(n=e['n'], place=e['place'], own=e['own'], b=e['b'], k=np.packbits(e['k']).tobytes().hex(), kshape=e['k'].shape) for e in keep]
        if c == 'P4A':                                                                                         # faint share: every built window is in exactly one cell's test; P holds all of them
            fs = collections.defaultdict(lambda: [0, 0])
            for j in range(len(P.comps)):
                wi, ci = int(P.comps[j, 0]), int(P.comps[j, 1]); K = (P.lab[wi] == ci) & P.pap[wi]
                if K.sum() < 100: continue
                s = W[P.names[wi]]['seg']; fs[s][1] += 1; fs[s][0] += int(np.digitize(P.comps[j, 7], (208.0, 226.0)) == 0)
            for s, (f, a) in fs.items(): out['segments'].setdefault(s, {})['faint_share'] = dict(faint=f, all=a, share=round(f / a, 4) if a else None)
    out['total'] = dict(places=sum(out['cells'][c]['places'] for c in out['cells']), letters=sum(out['cells'][c]['letters'] for c in out['cells']),
                        per_half={c: out['cells'][c]['places'] for c in out['cells']}, reach_120=None, reach_50_each=None)
    out['total']['reach_120'] = out['total']['places'] >= 120; out['total']['reach_50_each'] = all(v >= 50 for v in out['total']['per_half'].values())
    out['proximity'] = dict(dropped=X['dropped'], fused=X['fused'], no_mesh_points=X.get('no_mesh_points'))
    json.dump(out, open(f'{HERE}/COUNT_P4.json', 'w'), indent=1); np.savez(f'{HERE}/PLACES_P4_letters.npz', letters=json.dumps(LT))
    with open(f'{HERE}/PLACES_P4.tsv', 'w') as f:
        f.write('\t'.join(rows[0]) + '\n'); [f.write('\t'.join(str(v) for v in r.values()) + '\n') for r in rows]
    print(json.dumps(dict(cells=out['cells'], segments=out['segments'], total=out['total']), indent=1)); print('COUNT_P4.json', md5f(f'{HERE}/COUNT_P4.json'))
if __name__ == '__main__': main()
