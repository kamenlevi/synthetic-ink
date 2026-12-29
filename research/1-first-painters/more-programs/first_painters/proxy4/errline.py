""""""
import sys, re, os
t = open(sys.argv[1], errors='replace').read().splitlines()
for l in t:
    m = re.match(r'\s*File "([^"]+)", line (\d+), in ([\w<>]+)\s*$', l)
    if m: print(os.path.basename(m[1]), m[2], m[3])
m = [re.match(r'([A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit|Warning))\b', l) for l in t]; m = [x[1] for x in m if x]; print('class:', m[-1] if m else 'no exception line found', '| lines', len(t))
