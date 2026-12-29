"""lab p4tune: gates for bands3_audit's per-mode outputs ((271) 1 on the screen's layout, MixD(8, 6, 4), 8 FE3 view calls a batch). Same gates as bands2_audit 34c73f63:
  IDENTITY: COLLAPSED == MATCHED slot md5s (x, y), every slot, every k; CURRIC k < switch == BROAD; and MATCHED == NODIAL (the dial forced at F_T' x 1.0 equals the undialled T' stream byte for byte).
  DRAW AUDIT (rendered): logged factors per mode / phase, quartiles vs the law within 10 % (MATCHED, COLLAPSED: all == 1); n must reach 0..7 in every batch.
  
  KNOWN-BAD: FAINT_SHIFT vs FAINT's law must fail. CLIP: <= 5 % per mode (own flag). G8 ratios to MATCHED reported.
"""
import os, sys, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
md5f(f'{HERE}/dial_bright.py') == 'a61962633a9c29e2fc88ae1106a28c9c' or sys.exit('REFUSED: dial_bright')
import numpy as np, dial_bright as DB
TOL, POD_STEPS, VPB = 0.10, 19200, 8
def law_q(m): return [1.0] * 3 if m[0] == 'const' else [float(m[1] * (m[2] / m[1]) ** q) for q in (.25, .5, .75)]
def qgate(f, law):
    f = np.asarray(f, float); fq = [float(np.percentile(f, q)) for q in (25, 50, 75)]; lq = law_q(law); rel = [x / y - 1 for x, y in zip(fq, lq)]
    return dict(n=int(len(f)), factor_q=fq, law_q=lq, rel=rel, PASS=bool(np.all(f == law[1])) if law[0] == 'const' else all(abs(x) <= TOL for x in rel))
if __name__ == '__main__':
    bf, bmd5, out = sys.argv[1:4]; names = ['MATCHED', 'COLLAPSED', 'BROAD', 'FAINT', 'CURRIC', 'FAINT_SHIFT', 'NODIAL']; ins = dict(zip(names, sys.argv[4:11])); len(sys.argv) == 11 or sys.exit(__doc__)
    os.path.exists(out) and sys.exit('REFUSED: output exists'); md5f(bf) == bmd5 or sys.exit('REFUSED: band file md5'); BF = json.load(open(bf))
    J = {q: json.load(open(p)) for q, p in ins.items()}; [J[q]['mode'] == q and J[q]['bands_md5'] == bmd5 or sys.exit(f'REFUSED: {q} input') for q in names]
    K = {J[q]['k'] for q in names}; S0 = {J[q]['seed'] for q in names}; len(K) == 1 and len(S0) == 1 or sys.exit('REFUSED: inputs differ in k / seed'); K = K.pop(); SW = K // 2
    T = lambda L: [tuple(m) for m in L]; BRD, FNT = T(BF['modes']['BROAD']['modes'])[0], T(BF['modes']['FAINT']['modes'])[0]
    LAWS = {'MATCHED': T(BF['modes']['MATCHED']['modes']), 'COLLAPSED': T(BF['audit_only']['COLLAPSED']['modes']), 'BROAD': [BRD], 'FAINT': [FNT], 'CURRIC': [BRD, FNT], 'FAINT_SHIFT': [FNT]}
    O = dict(tool='bands3_combine.py', code=md5f(os.path.abspath(__file__)), bands_md5=bmd5, inputs={q: [os.path.abspath(p), md5f(p)] for q, p in ins.items()}, k=K, seed=S0.pop(), layout=J['MATCHED']['layout'], modes={})
    for q in LAWS:
        R = J[q]['dial']['rows']; nb = {}
        for k, n, v, ph, f in R: nb.setdefault(k, set()).add(n)
        n_ok = all(nb.get(k) == set(range(VPB)) for k in range(K))
        draw = [qgate([r[4] for r in R if r[3] == ph], LAWS[q][ph]) for ph in range(len(LAWS[q]))]
        O['modes'][q] = dict(views=len(R), n_is_0_to_7_every_batch=n_ok, draw_rendered=draw, draw_PASS=all(x['PASS'] for x in draw) and n_ok, clip255_share=J[q]['clip255_share'], clip_PASS=J[q]['clip255_share'] <= 0.05, G8=J[q]['G8'], G5=J[q]['G5'])
    O['modes']['NODIAL'] = dict(clip255_share=J['NODIAL']['clip255_share'], clip_PASS=J['NODIAL']['clip255_share'] <= 0.05, G8=J['NODIAL']['G8'], G5=J['NODIAL']['G5'])
    for q in O['modes']: O['modes'][q]['G8_ratio_vs_MATCHED'] = O['modes'][q]['G8'] / O['modes']['MATCHED']['G8']
    sl = {q: J[q]['slots'] for q in names}; diff = lambda x, y, n: [k for k in range(n) if sl[x][k] != sl[y][k]]
    O['identity_collapsed'] = dict(PASS=not diff('COLLAPSED', 'MATCHED', K), first_fails=diff('COLLAPSED', 'MATCHED', K)[:20]); O['identity_curric_phase0'] = dict(PASS=not diff('CURRIC', 'BROAD', SW), first_fails=diff('CURRIC', 'BROAD', SW)[:20])
    O['identity_matched_nodial'] = dict(PASS=not diff('MATCHED', 'NODIAL', K), first_fails=diff('MATCHED', 'NODIAL', K)[:20]); O['matched_vs_broad_batches_differ'] = len(diff('MATCHED', 'BROAD', K))
    sch = {}
    for sd in BF['seeds']:
        for q in ('MATCHED', 'BROAD', 'FAINT', 'CURRIC'):
            ms = T(BF['modes'][q]['modes']); psw = BF['modes'][q]['switch'] if len(ms) == 2 else 10 ** 12; F = {0: [], 1: []}
            for k in range(POD_STEPS):
                ph = 0 if k < psw else 1
                for n in range(VPB): F[ph].append(DB.factor(ms[ph], sd, -1, ph, (k, n)))
            sch[f'{q}:{sd}'] = [qgate(F[ph], LAWS[q][ph]) for ph in range(len(ms))]
    O['draw_schedule'] = dict(steps=POD_STEPS, views_per_batch=VPB, results=sch, PASS=all(x['PASS'] for v in sch.values() for x in v))
    O['known_bad_flagged'] = not O['modes']['FAINT_SHIFT']['draw_PASS']
    O['PASS'] = all(O[i]['PASS'] for i in ('identity_collapsed', 'identity_curric_phase0', 'identity_matched_nodial', 'draw_schedule')) and all(O['modes'][q]['draw_PASS'] for q in ('MATCHED', 'COLLAPSED', 'BROAD', 'FAINT', 'CURRIC')) and O['known_bad_flagged']
    O['clip_all_PASS'] = all(O['modes'][q]['clip_PASS'] for q in O['modes'])
    json.dump(O, open(out + '.tmp', 'w'), indent=1); os.replace(out + '.tmp', out)
    print('BANDS3', 'PASS' if O['PASS'] else 'FAIL', {i: O[i]['PASS'] for i in ('identity_collapsed', 'identity_curric_phase0', 'identity_matched_nodial', 'draw_schedule')}, 'known-bad flagged', O['known_bad_flagged'], 'clip all', O['clip_all_PASS'], out, md5f(out))
    for q, m in O['modes'].items(): print(q, m.get('views'), [[round(x, 3) for x in d['rel']] + [d['n']] for d in m.get('draw_rendered', [])], 'clip', round(m['clip255_share'], 5), 'G8 ratio', round(m['G8_ratio_vs_MATCHED'], 3))
