"""t_drop.py: an arm with a spoiled log must be dropped alone and the other arm must be saved. 3 CPU steps, no letter."""
import sys, os, shutil; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ['DEV'] = 'cpu'; import ft2
f = ft2.logs_of
def bad(arms, s): L = f(arms, s); L['U1R0'] = [dict(q) for q in L['U1R0']]; L['U1R0'][1].update(x_md5='0', x_sum=L['U1R0'][1]['x_sum'] + 1e4); return L
ft2.logs_of = bad; ft2.train('U4R0', 511, 511, 3, 'test/drop'); print(sorted(os.listdir('test/drop')))
