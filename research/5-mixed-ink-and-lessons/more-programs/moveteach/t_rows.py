"""t_rows.py: mt.py's own rows_test(), unchanged, with half the memory: run A's batch 3 (made twice, once after a pause) is made and stored first, then A is dropped before the test builds run B. Labels and scans of half P4A only, no reader"""
import sys, os, gc; sys.path.insert(0, 'LABS/moveteach/code'); import mt as T; O = T.O; ok = []
m = T.Mix(511, O.Nothing(), O.bare_rule(), None, 'A'); made = [m.at(3), O.From(m, 2).at(1)]; lay = m.lay; assert made[0][0] is not made[1][0]; del m; gc.collect()


class A:
    def __init__(s): s.lay, s.i = lay, 0
    def at(s, k): assert k == 3; s.i += 1; return made[s.i - 1]


def end(): print(f'rows: {sum(ok)} of {len(ok)} PASS, mt.py {O.md5f(T.__file__)}, peak MB', O.small(99999), flush=True); sys.exit(0 if all(ok) else 1)


T.rows_test(A(), lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)), end)
