""""""
import os, re, sys; H = os.path.dirname(os.path.abspath(__file__)); t = open(f'{H}/podres.py').read(); a = t.index('def cores('); b = t.index("R['cores'] ="); g = dict(os=os); exec(t[a:b], g); T = sys.argv[1]; me = min([os.cpu_count()] + ([len(os.sched_getaffinity(0))] if hasattr(os, 'sched_getaffinity') else [])); n = 0
def ok(s, x):
    global n; n += 1; print(f'{n} {s}: {bool(x)}'); assert x, s
def put(d, **f): os.makedirs(f'{T}/{d}/cpu', exist_ok=True); [open(f'{T}/{d}/' + k.replace('__', '/').replace('_dot_', '.'), 'w').write(v) for k, v in f.items()]; return g['cores'](f'{T}/{d}')
ok('cgroup 2, 13.6 cores', put('a', cpu_dot_max='1360000 100000') == min(13.6, me)); ok('cgroup 2, no quota', put('b', cpu_dot_max='max 100000') == me); ok('cgroup 1, 13.6 cores', put('c', cpu__cpu_dot_cfs_quota_us='1360000', cpu__cpu_dot_cfs_period_us='100000') == min(13.6, me)); ok('cgroup 1, no quota', put('d', cpu__cpu_dot_cfs_quota_us='-1', cpu__cpu_dot_cfs_period_us='100000') == me); ok('nothing readable: the machine count', g['cores'](f'{T}/none') == me); ok('a broken file is ignored', put('e', cpu_dot_max='x y') == me)
i = t.index("end('SLOW_HOST', 19)"); ok('the stop comes before pip, the fetch and any training', all(i < t.index(s) for s in ("'pip', 'install'", "R['fetch_s']", "def seed("))); print('ALL', n, 'TRUE')
