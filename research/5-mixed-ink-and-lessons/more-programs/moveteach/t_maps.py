"""the maps, learn and halt paths of jm.py with a made-up reader that returns layer 9, on letters of the TRAINING half (FM_clearB): do the scores equal a plain calculation from the crops? No judged letter, no real reader."""
import sys, os, tempfile, json; sys.path.insert(0, 'LABS/moveteach/code'); import jm as J, numpy as np, cv2, torch
W = J.W; J.KIT = J.KIT.replace('kit_P4A', 'kit_P4B'); J.LIST, J.CROPS = J.LIST.replace('clearA', 'clearB'), J.CROPS.replace('clearA', 'clearB'); J.go = lambda w: None; net = lambda x: x[:, 9]; J.reader = lambda b, r, a, s: (net, 'made-up'); W.net_of = lambda: None; W.load = lambda b, a, s: net; ok = []
say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True))
with tempfile.TemporaryDirectory() as d:
    J.H = d; J.maps('A', 511, 'M1', 0, 30); z = np.load(f'{d}/out/maps/M1_511_0of30.npz'); E = J.judged(); M = np.load(J.LIST); st = json.load(open(f'{J.KIT}/STORES.json'))['stores']; X = W.rows(J.CROPS); sv, pp = W.rows(f'{J.KIT}/sv_0.npy'), W.rows(f'{J.KIT}/pap_0.npy'); g = []
    for k, s in zip(z['k'], z['s']):
        i = E['i'][k]; v, p = sv(st[E['win'][k]][1])[:, ::8, ::8], np.unpackbits(pp(st[E['win'][k]][1]), axis=-1).astype(bool)[::8, ::8]; a, b, c = np.percentile(v[:, p], [25, 50, 75]); ink = (M['sd'][i] <= 0) & ~M['bad'][i]; ink[:24] = ink[104:] = False; ink[:, :24] = ink[:, 104:] = False
        for q in (0, 1): x = (X(i)[q][9].astype(np.float32) - b) / max(c - a, 1); g.append(abs(cv2.GaussianBlur(1 / (1 + np.exp(-x)), (0, 0), 1.5)[ink].mean() - s[q]))
    say(f'{len(z["k"])} letters: scores equal a plain calculation (largest gap {max(g):.1e})', max(g) < 1e-5); say('at most 4 letters a place, every letter with 50 px or more', np.bincount(np.unique(E['place'], return_inverse=True)[1]).max() <= 4 and min(q.sum() for q in E['ink']) >= 50)
    J.NPAIR = 24; [J.learn('A', 511, a, p, 2) for a in ('NONE', 'OWN551', 'PUB') for p in (0, 1)]; own, mv = J.won('OWN551', 511), J.won('OWN551', 511, 4); say('learning check: 24 pairs in order from two parts, own place and moved', len(own) == 24 and len(mv) == 24); say('the same made-up reader gives the same answer under every name', (own == J.won('NONE', 511)).all())
    import mt as T; m = T.Mix(511, T.O.Nothing(), T.O.bare_rule(), None, 'A'); o, K, seen = m.views(551, 5000, 3); K = K & seen.all(0); w = [((np.where(seen, o[q][0], 0)[9].astype(np.float32) - o[q][1][0]) / o[q][1][1])[K].mean() for q in ('own', 'bare', 'MNEW', 'pasted')]; r = [x for x in json.load(open(f'{d}/out/learn/OWN551_511_1of2.json')) if x[0] == 3][0]; say('pair 3 equals a plain calculation', np.abs(np.array(r[2:]) - w).max() < 1e-4)
    open(f'{d}/FILED_MT_A1.md', 'w').write('x'); J.halt(); say('the stop is written once, equal readers stop', 'STOP' in open(f'{d}/out/STOP_511.txt').read())
    try: J.learn('A', 511, 'MNEW', 0, 2); s = False
    except SystemExit as e: s = 'unread' in str(e.code)
    say('no other arm of start 511 can be looked at before all three starts are trained', s)
print(f'{sum(ok)} of {len(ok)} PASS', W.clock())
