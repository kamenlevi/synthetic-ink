"""Builds code/obs_twin_v5b.py from obs_v5b.py c990676c by asserted text replacement: K placements per unit in synth mode (strong 4, others 2).
Placement 0 uses obs_v5b's own rng parts (tries 0 .. SYN_TRIES-1); placement kk uses tries kk*SYN_TRIES .. (kk+1)*SYN_TRIES-1. Nothing else changes."""
import hashlib
S='LABS/first_painters/code/'; t=open(S+'obs_v5b.py').read(); assert hashlib.md5(t.encode()).hexdigest().startswith('c990676c')
def rep(a,b):
    global t
    assert t.count(a)==1,(t.count(a),a); t=t.replace(a,b)
rep("            bk = wbank(fold, n)\n", "            bk = wbank(fold, n); got_k = []   # twin gate: K placements per unit\n")
rep("                for tr in range(SYN_TRIES):\n                    _gp = gen.positions; gen.positions = mpos\n",
    "                for tr in range(SYN_TRIES * TWIN_K[st]):\n                    kk = tr // SYN_TRIES\n                    if any(g_[4] == kk for g_ in got_k): continue\n                    _gp = gen.positions; gen.positions = mpos\n")
rep("                    if v is not None: got = (v, crs, outv, dict(src=pu_[0]['src'], src_seg=pu_[0]['seg'], try_=tr)); break\n                    del outv\n",
    "                    if v is not None:\n                        got_k.append((v, None, None, None, kk))\n                        for ci, cy, cx, c, pmk, bb in crs:\n"
    "                            d = rec('synth', c, st, n, f'{n}|syn|{u[\"k\"]}|p{kk}|{v[\"k\"]}', ci, cy, cx, pmk, bb, tmed=v['tmed'], real_uid=f'{n}|real|{u[\"k\"]}', src=pu_[0]['src'], src_seg=pu_[0]['seg'], try_=tr, k_place=kk)\n"
    "                            data.append(d); a3_add(d, outv)\n                        a3_flush()\n                    del outv\n            got = got_k or None\n")
rep("        elif got is None: MATCH['units_no_synth'][st] += 1\n", "        elif got is None: MATCH['units_no_synth'][st] += 1\n        elif MODE == 'synth': pass   # twin gate: records already added per placement\n")
rep("SEED = int(cfg.get('seed', 0)) if MODE == 'synth' else 0\n", "SEED = int(cfg.get('seed', 0)) if MODE == 'synth' else 0\nTWIN_K = dict(strong=4, mid=2, faint=2)\n")
open(S+'obs_twin_v5b.py','w').write(t); print(hashlib.md5(t.encode()).hexdigest())
