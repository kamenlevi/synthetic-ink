"""sim2.py SIDE N: as sim.py (same draws per setting, donor outlines only, filed real means), for the final 108-window donor file: v6apart, v7new, and v7new with the turn off."""
import sys, os; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); t = open(f'{H}/tests/sim.py').read(); i = t.index('SETS = ['); j = t.index('\n', i)
t = t[:i] + "SETS = [('v6apart', grp == 'old', {}), ('v7new', grp != '', {}), ('v7new, turn off', grp != '', dict(SR=0.))]" + t[j:]; exec(compile(t, f'{H}/tests/sim.py', 'exec'))
