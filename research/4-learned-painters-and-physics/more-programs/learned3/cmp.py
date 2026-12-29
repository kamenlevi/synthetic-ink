"""compare two judge tables line by line: cmp.py SLOW FAST"""
import re, sys
def rd(f):
    d, s = {}, ''
    for l in open(f):
        if l.startswith('side'): s = l[5]
        m = re.match(r'\s+(\w+)\s+\d+ measures \| (.+?)\s*\| ([\d.]+) \[([\d.]+), ([\d.]+)\]', l)
        if m: d[s, m[1], m[2]] = tuple(map(float, m.groups()[2:]))
    return d
a, b = rd(sys.argv[1]), rd(sys.argv[2])
for k in a: print(k[0], k[1].ljust(5), k[2].ljust(38), a[k][0], '|', b.get(k, ('-',))[0])
v = [abs(a[k][0] - b[k][0]) for k in a if k in b]; print('compared', len(v), 'of', len(a), 'largest difference %.3f' % max(v))
