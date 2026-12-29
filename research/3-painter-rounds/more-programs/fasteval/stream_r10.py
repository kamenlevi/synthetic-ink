"""lab fasteval stream_r10.py: probe.py cbdbe6de's own `stream T2R10 511`, with the one argument it leaves empty. probe.py is imported UNCHANGED (md5 checked).
probe.build passes r10=None; train3p4r2.real_source (6dacd7bb) wants the path of R10.json for the T2R10 cell and checks its md5 de1b6d06 itself. Here a.r10 is that path when real_source is called; nothing else differs.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import probe as Q
Q.md5f(Q.__file__) == 'cbdbe6de73e5f8797881f7a268527358' or Q.stop('probe.py is not the checked cbdbe6de')
R10 = f'{Q.P4D}/r2/R10.json'; _build = Q.build
def build(stream, seed, px, a2, R2):
    stream == 'T2R10' or Q.stop('T2R10 only'); f = R2.real_source
    def real_source(a, *q): a.r10 = R10; return f(a, *q)
    R2.real_source = real_source
    try: return _build(stream, seed, px, a2, R2)
    finally: R2.real_source = f
if __name__ == '__main__': sys.argv[1:] == ['run'] or Q.stop(__doc__); Q.build = build; Q.cmd_stream('T2R10', 511)
