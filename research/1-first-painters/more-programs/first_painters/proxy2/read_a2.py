"""Reading of A2 (rules: RECIPE_A2.md). read_a2.py level DIR | read_a2.py rise DIR NET. Clean test windows, surface components and the error bars come from proxy_clean.py a07e8b4a and analyze.py efe72f1f, unchanged."""
import sys, json, os; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import a2, px
sys.argv = ['proxy_clean.py', 'import']; sys.path.insert(0, a2.CODE); import proxy_clean as pc, analyze as an; sys.argv = ['read_a2.py'] + ARG
import numpy as np
GMIN, HIGH = .05, .20
def prepare(P):
    J = json.load(open(f'{pc.S}/data/WINCLEAN_1215.json'))['proxy']; RV = json.load(open(f'{pc.S}/data/WINCLEAN_REV_1215.json'))['proxy']; drop = {c: {w for w, v in J[f'{c}_win']['test_vs_plant'].items() if v >= .01} | {w for w, v in RV[c].items() if v >= .01} for c in P['cells']}; comp = json.load(open(pc.CF)); kept = {n for c, q in P['split']['cells'].items() for n in pc._man if pc.seg(n) in q['test_segs'] and n not in drop[c]}; pc.patch(comp, drop); print('test windows', len(kept), '| surface components', len({comp[n] for n in kept})); return drop
def get(P, net, am):
    R = {k: v for k, v in an.load(P, f'a2{net}_A').items() if k[2] in am}; assert len(R) == 2 * len(P['cells']) * 3 * len(am), f'{net}: incomplete'; return an.Read(P, R)
def lines(E, b, am):
    for a, t in (('REAL', 'other papyrus (test)'), ('TRAINWIN', 'its own training windows')):
        for n in am: print(f"   {t}, {n} %: AUC {an.fm(E.ci(E(a, 'u_auc', n, (b,))))} | measured chance {E(a, 'u_auc0', n, (b,))[E.k]:.3f} | over chance {an.fm(E.ci(E.gain(a, n, (b,))))} | recovery at 5 % FPR {E(a, 'u_r05', n, (b,))[E.k]:.3f} (chance {E(a, 'u_r0', n, (b,))[E.k]:.3f})")
def level(P):
    o = {}; ch = json.load(open(f"{P['dir']}/runs/A2_STEPS.json"))['choice']
    for n, c in ch.items(): print(f"network {n}: {c['steps']} steps | training loss flat: {'yes' if c['flattened'] and not c['cut_by_budget'] else 'NO - a fail of this network is also a fail of the time budget'}")
    for net in a2.NETS:
        E = get(P, net, (100,)); o[net] = []; print(f'#### network {net}, 100 % of the planting windows, real ink only')
        for b in range(3):
            g, t = E.ci(E.gain('REAL', 100, (b,))), E.ci(E.gain('TRAINWIN', 100, (b,))); ok = bool(g['lb'] > GMIN); o[net] += [px.BINS[b]] * ok; print(f'== {px.BINS[b]}'); lines(E, b, (100,)); hi = t['v'] >= HIGH
            print(f"   lower bound {g['lb']:+.3f} > {GMIN}: {'MET' if ok else 'NOT MET'} | true gain needed for an 80 % chance {GMIN + 2.49 * g['se']:.3f} | " + ('goes on to 25 % and 50 %' if ok else 'fits its own windows, does not carry over to other papyrus' if hi else 'does not even fit its own windows well: learning is the limit, transfer not tested'))
    json.dump(o, open(f"{P['dir']}/runs/A2_LEVEL.json", 'w')); print('bins that go on:', o, '' if any(o.values()) else '| none: SCRATCH READERS ARE CLOSED')
def rise(P, net):
    E = get(P, net, a2.AMOUNTS); went = json.load(open(f"{P['dir']}/runs/A2_LEVEL.json"))[net]; print(f'#### network {net}')
    for b in range(3):
        g, s = E.ci(E.gain('REAL', 100, (b,))), E.ci(E.slope(lambda n: E.gain('REAL', n, (b,)))); ok = px.BINS[b] in went and g['lb'] > GMIN and s['lb'] > 0; print(f'== {px.BINS[b]}'); lines(E, b, a2.AMOUNTS); print(f"   change per doubling {an.fm(s)}, lower bound {s['lb']:+.3f} > 0: {bool(s['lb'] > 0)} | {'THE PROXY IDEA SURVIVES IN THIS BIN' if ok else 'does not survive'}")
if __name__ == '__main__': px.guards(); P = px.load_plan(ARG[1]); prepare(P); level(P) if ARG[0] == 'level' else rise(P, ARG[2])
