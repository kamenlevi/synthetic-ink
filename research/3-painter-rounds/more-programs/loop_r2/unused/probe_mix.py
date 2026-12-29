"""probe_mix.py SEED [N]: candidate r2mix in FASTEVAL's screen. Imports probe.py cbdbe6de UNCHANGED and adds one stream: DVA4's own batches (same real, blank and painted crops), with the crops counted differently.
r2mix = 1x's mix at 4x's paint: each real crop counts 4 times, each blank crop twice, each painted crop once -> 32 real / 16 blank / 16 painted = 50 / 25 / 25 % (DVA4: 8 / 8 / 16 = 25 / 25 / 50 %).
r2mixoff = every crop once = DVA4: the OFF check; its sums must equal M_DVA4_<seed>.npz. Sums only: no letter, no score. Writes M_r2mix_<seed>.npz and M_r2mixoff_<seed>.npz where probe.py keeps them."""
import sys, os; sys.path.insert(0, 'LABS/fasteval/code'); import probe as Q
MIX = list(range(8)) * 4 + list(range(8, 16)) * 2 + Q.pr(16, 8)
def install(Q):
    b0 = Q.build; Q.STREAMS['r2mix'] = ('P4A', {'r2mix': (MIX, None), 'r2mixoff': (list(range(32)), None)}); Q.build = lambda st, *a: b0('DVA4' if st == 'r2mix' else st, *a)
if __name__ == '__main__':
    Q.md5f(Q.__file__) == 'cbdbe6de73e5f8797881f7a268527358' or Q.stop('probe.py is not the checked cbdbe6de'); install(Q); Q.cmd_stream('r2mix', *sys.argv[1:])
