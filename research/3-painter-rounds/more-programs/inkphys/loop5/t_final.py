"""final.py and round.guarded on made-up words; and the odd places stay shut without the judge's line"""
import sys, os, subprocess; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import final as F; from round import guarded
R, N, C = 'REACHED', 'NOT REACHED', 'CANNOT TELL'; J = lambda ws, h='P4A': dict(cells={f'v | {h} {f} {fr}': dict(word=w) for (f, fr), w in zip([('gbm', 'crop'), ('gbm', 'window'), ('cnn', 'crop'), ('cnn', 'window')], ws)}); ok = []
ok += [F.half_word(J([R] * 4), 'P4A') == R, F.half_word(J([R, R, R, C]), 'P4A') == C, F.half_word(J([R, N, C, R]), 'P4A') == N, F.half_word(J([R, R]), 'P4A') == C, F.half_word(dict(cells={}, WORD='NO WORD (control)'), 'P4A') is None]
ok += [F.p4a(R, R) == R, F.p4a(R, N).startswith('CONTRA'), F.p4a(N, R).startswith('CONTRA'), F.p4a(R, C) == R, F.p4a(N, C) == N, F.p4a(C, N) == C, F.p4a(None, R) == 'NO WORD (control)', F.p4a(R, None) == R]
ok += [F.final(R, R) == R, F.final(R, N) == N, F.final(N, R) == N, F.final(R, C) == C, F.final(F.p4a(R, N), R).startswith('NOT DECIDED'), F.final(R, None) == 'NO WORD (control)', F.final('NO WORD (control)', R) == 'NO WORD (control)']
ok += [guarded(R, .484) == C, guarded(R, .52) == R, guarded(N, .516) == C, guarded(N, .48) == N, guarded(R, .5) == R]
shut = [subprocess.run([sys.executable, '-I', '-B', f'{F.HERE}/{a[0]}', *a[1:]], capture_output=True, text=True) for a in (['final.py', 'none', 'v4ro1'], ['crops_loop.py', 'real', 'P4A', 'FINAL', '/tmp/never.npz'], ['crops_loop.py', 'paint', 'P4A', 'FINAL', 'versions/v2.json', '0', '1', '/tmp/never.npz'])]; ok += [p.returncode != 0 and 'FINAL letters are closed' in p.stderr for p in shut]
print(len(ok), sum(ok), 'TEST', 'PASS' if all(ok) else 'FAIL', [i for i, x in enumerate(ok) if not x])
