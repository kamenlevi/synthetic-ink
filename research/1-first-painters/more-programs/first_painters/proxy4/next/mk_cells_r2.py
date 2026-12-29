"""ROUND 2 CELL MANIFEST ((260) ebee92e8 2, amended by (264) c9cf7295, (265) acdd04e0, (267) f42a4db5, (268) 5dcPLACE_A94; the painter lab). One row per training cell: paint (None / T / U / T'), level L (pairs = 2L; crops 8 real + blank + 2*2L),
real Paris4 set (R0 = public only; R10 = R10.json de1b6d06; R40 = C_PUBF_M's 40; Rall = the P4B union), seeds. F_FE3 in (256a)'s ratio form (265 B / 267 1): U 1.36; T 1.36 x C_PUBF_M.G8 / M0.G8 (961b7e80, read from the file); T' 1.36 x G8_all / M0.G8 with G8_all = 0.0836173406 ((268) 2, the checker 00:21: one value for trainer, read and manifest). v3: C6S and its replay removed ((271) 3). v4: (260) 5 branches per Read 3 / (272) 18025674: (c) the fake-only cell TFO added (0 real + 4 blank + 6 pairs, paint T, R0's blank slots, 2 seeds, read in R2-2 beside); (a) T8R40 not added.
"""
import json, sys, os, hashlib
out = sys.argv[1]; os.path.exists(out) and sys.exit('REFUSED: output exists'); M0 = 0.11015919997499535   # M0['G8'] exactly as train3p4f / read_p4g use it
LAY = {1: (8, 4, 2), 2: (8, 6, 4), 4: (8, 8, 8), 'FO': (0, 4, 6)}; F = {'U': 1.36, 'T': 1.36 * json.load(open('LABS/p4mirror/out/C_PUBF_M.json'))['C']['G8'] / M0, "T'": 1.36 * 0.0836173406 / M0}   # (268) 2 + the checker 00:21: G8_all unrounded = targets() on T_P4_VC_P4B cd2ef462, the same value as train3p4r2 / read_p4r2
S2, S3 = [511, 512], [511, 512, 513]
cells = [('A10', None, None, 'R10', S2), ('A40', None, None, 'R40', S3), ('AR', None, None, 'Rall', S3),
         ('T1R0', 'T', 1, 'R0', S3), ('T2R0', 'T', 2, 'R0', S2), ('T4R0', 'T', 4, 'R0', S2),
         ('T1R40', 'T', 1, 'R40', S2), ('T2R40', 'T', 2, 'R40', S2), ('T4R40', 'T', 4, 'R40', S2),
         ('T2R10', 'T', 2, 'R10', S2), ('T2Rall', 'T', 2, 'Rall', S2),
         ('U1R0', 'U', 1, 'R0', S3), ('U4R0', 'U', 4, 'R0', S2), ('U1R40', 'U', 1, 'R40', S2),
         ("T'1R0", "T'", 1, 'R0', S3), ("T'1R40", "T'", 1, 'R40', S3),
         ('TFO', 'T', 'FO', 'R0', S2),          # v4: (260) 5 (c), (272)
         ]          # C6S out: (269) / RESULT_P4TUNE_ADD1 / (271) 3
rows = []
for n, p, L, R, ss in cells:
    r, b, pp = LAY[L] if L else (8, None, 0); rows.append(dict(cell=n, paint=p, F_FE3=F.get(p), level=L, layout=None if L is None else dict(real=r, blank=b, pairs=pp, crops=r + b + 2 * pp), real_set=R, seeds=ss,
                     note={'C6S': "(268) 1: T1R0 with the outline side replaced by P4B items (lab p4tune's build)", 'A10': 'anchor: PUB + R10, no paint (mirror train3p40m layout)', 'A40': 'anchor: PUB + R40 (mirror PUB40)', 'AR': 'anchor: PUB + Rall (mirror PUBR)', 'TFO': '(260) 5 (c) addition per (272): fake only, 0 real + 4 blank + 6 pairs, paint T; read in R2-2 (beside), not in R2-1'}.get(n, '')))
rep = [dict(cell='T4R40', seed=511, why='(260) 2: T4R40 lowest seed, (258) 5')]
scored_only = [dict(cell='PUB', why='(260) 2: MB-0B, tonight\'s PUB weights s511-513, scored on P4A only')]
pods = sum(len(r['seeds']) for r in rows) + len(rep)
later = ["(260) 5 (a) T8R40: NOT ADDED (Read 3 (i) NO DIFFERENCE SHOWN; (272))", "(260) 5 (c) fake-only: ADDED as row TFO (Read 3 (ii) AHEAD; (272) 18025674)", "(264)/(265)/(269) C6 and C6S: not in Round 2 (Round 3 if built and gated)"]
hashlib.md5(open('LABS/p4mirror/out/C_PUBF_M.json', 'rb').read()).hexdigest() == '961b7e800153699b4f2927e23072c677' or sys.exit('REFUSED: C_PUBF_M is not 961b7e80')
J = dict(rows=rows, replays=rep, scored_only=scored_only, pods=pods, branch_additions=later, fileds=dict(r260='ebee92e8', r264='c9cf7295', r265='acdd04e0', r267='f42a4db5', r268='5dcPLACE_A94', r271='e1bfa33f', r272='18025674'), R10='de1b6d060bea33f1ba17d974edb19526',
         C_PUBF_M='961b7e800153699b4f2927e23072c677', code=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest())
json.dump(J, open(out, 'w'), indent=1)
for r in rows: print(f"{r['cell']:7s} paint {str(r['paint']):4s} F_FE3 {r['F_FE3'] if r['F_FE3'] is None else round(r['F_FE3'], 4)!s:7s} L {r['level']} {r['layout'] and (r['layout']['real'], r['layout']['blank'], r['layout']['pairs'], r['layout']['crops'])} {r['real_set']:4s} seeds {r['seeds']}")
print('replays', [(x['cell'], x['seed']) for x in rep], '| pods', pods, '|', out, hashlib.md5(open(out, 'rb').read()).hexdigest())
