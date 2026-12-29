"""loop/ft/bound/dose2.py OUT.json N STREAM [STREAM ...]: dose.py 506dbe9e's count (kept byte-equal), with the checker's 00:01 question added: in each slot group, R0 (an arm's base slots: for AR its own real-ink slots from the r2-ar log; for a NEW= painter PUB's base) and the painted slots pr(16, 8) of a NEW= painter,
how many DISTINCT crops fill the inked slots over the N batches (md5 of the crop's image bytes and, separately, of its label bytes), and the spread of ink px a batch (sd, min, max). The same build as dose.py: batch seed 511, 4 helpers, the first N batches. CPU only; trains nothing, opens no scoring letter, no score."""
import sys, os, json, time, hashlib; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import ft2 as T, numpy as np
Q = T.Q; Q.md5f(T.__file__) == '64b7c066b5PLACE_A721db87920fc3486c38' or Q.stop('ft2.py'); out, N, S = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; os.path.exists(out) and Q.stop('there already'); R2, px, a2, torch = Q.frozen(); Q.pins(); J = {}
h = lambda x: hashlib.md5(np.ascontiguousarray(np.asarray(x)).tobytes()).hexdigest()
for st in S:
    nm = st.split(':')[0].replace('NEW=', ''); G = {'R0': list(Q.R0)} | ({'painted': Q.pr(16, 8)} if st.startswith('NEW=') else {}); t = time.time(); z = T.build(st, 511, px, a2, R2); a = R2.C.Ahead(z, 4, N); A = {g: dict(img=set(), lab=set(), px=[], inked=[], slots=0) for g in G}
    for k in range(N):
        X, Y = a.batch(None); X, Y = np.asarray(X), np.asarray(Y)
        for g, sl in G.items():
            sl = [i for i in sl if i < len(Y)]; A[g]['slots'] = len(sl); inked = [i for i in sl if (Y[i] == 1).any()]; A[g]['inked'].append(len(inked)); A[g]['px'].append(sum(int((Y[i] == 1).sum()) for i in inked))
            A[g]['img'] |= {h(X[i]) for i in inked}; A[g]['lab'] |= {h(Y[i]) for i in inked}
    [q.join(5) for q, *_ in a.P]; J[nm] = {g: dict(slots=v['slots'], inked_crops=float(np.mean(v['inked'])), inked_slot_fills=int(sum(v['inked'])), distinct_images=len(v['img']), distinct_labels=len(v['lab']), ink_px=float(np.mean(v['px'])), ink_px_sd=float(np.std(v['px'], ddof=1)), ink_px_min=int(min(v['px'])), ink_px_max=int(max(v['px']))) for g, v in A.items()} | dict(stream=st, batches=N, sec=round(time.time() - t))
    for g in G:
        r = J[nm][g]; print(f"DOSE2 {nm} {g}: {r['slots']} slots a batch, {r['inked_crops']:.1f} inked a batch = {r['inked_slot_fills']} inked fills over {N} batches, filled by {r['distinct_images']} distinct crops ({r['distinct_labels']} distinct label masks); ink px a batch {r['ink_px']:.0f} (sd {r['ink_px_sd']:.0f}, {r['ink_px_min']} to {r['ink_px_max']})", flush=True)
json.dump(dict(rows=J, code=Q.md5f(os.path.abspath(__file__))), open(out, 'x'), indent=1)
