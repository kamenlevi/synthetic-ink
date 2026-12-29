""""""
import os, json, flags3 as F, real3; S = 'LABS/first_painters/'; N = f'{S}/data/night'; D = f'{N}/read_d_S'
def est(E, n): g = lambda a: E.gain(f'{n}_{a}', 0, F.ALL); l, s = E.ci(g('R')), E.ci(g('R') - g('R25')); return {k: (float(q['v']), float(q['se'])) for k, q in (('level', l), ('more', s))}
if __name__ == '__main__':
    assert os.path.exists(f'{N}/V2_READ2/V2_FLAGS.json') and os.path.exists(f'{N}/V2_READ_ONCE2'), 'REFUSED: the V2 gate has not printed its pass / fail'
    P = json.load(open(f'{D}/FLAGS_d.json')); A = json.load(open(f'{D}/AUDIT_d.json')); assert all(F.A.md5f(f'{D}/{f}') == h for f, h in P['sealed'].items()), 'sealed files changed'; J = real3.sel(f'{S}/data/proxy4/LIST_ea1.json'); R, M = F.load(D, 'd', ('HS',), J, False); o = est(F.reader(R, J, real3.STEPS3['d'][0]), 'HS'); p = P['result']['pooled']
    assert round(o['level'][1], 3) == p['se_level'] and round(o['more'][1], 3) == p['se_more'], 'not the filed numbers'; assert (o['level'][0] > F.C_LEVEL) == (p['reads_real_ink'] == 'PASS') and (o['more'][0] > F.C_MORE) == (p['uses_more_ink'] == 'PASS')
    for k, nm, b in (('level', 'reads real ink: score above measured chance, trained on ALL real ink (R)', F.C_LEVEL), ('more', 'uses more ink: R minus R25 (a quarter of the real ink)', F.C_MORE)): v, s = o[k]; print(f'3d, {nm}: {v:+.3f} (SE {s:.3f}; bar > {b}) | noise tag: {A[k]["tag"]}')
    print('33 spent windows, 237 letters, 3 seeds, network HS at 19,200 steps (length not flat) | printed after the V2 gate, the judge (38) §5 | development screen, never credit')
