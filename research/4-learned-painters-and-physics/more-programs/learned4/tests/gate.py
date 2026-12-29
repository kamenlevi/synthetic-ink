"""gate.py FILE: the test page point 3, read off ratio4c.py's page: the TRAINED painter's gain of the ink switch ranks real letters above near bare with the lower end above .50, and the control's interval holds .50. End code 0 met, 3 not met, 4 the page can't be read. 'test' = made-up pages"""
import re, sys
def word(t):
    a = t.split('THE LINEAR TABLES ALONE')[0]; m = re.search(r'gain of the ink switch\s+real against near ([\d.]+) \[([\d.]+), ([\d.]+)\] \| control far against near ([\d.]+) \[([\d.]+), ([\d.]+)\]', a)
    if not m or 'THE TRAINED PAINTER' not in a: return 4, 'page not readable'
    if '276 letters never taught, 39 places' not in a: return 4, 'the page is not about 276 letters on 39 places (the judge 10:01:52)'
    v = [float(x) for x in m.groups()]; ok = v[1] > .5 and v[4] <= .5 <= v[5]; return (0 if ok else 3), f'GATE {"MET" if ok else "NOT MET"}: real {v[0]} [{v[1]}, {v[2]}], control {v[3]} [{v[4]}, {v[5]}]'
if __name__ == '__main__':
    if sys.argv[1] == 'test':
        p = lambda a, b, h='276 letters never taught, 39 places': f'side B, {h}\nTHE TRAINED PAINTER (the gate)\n{"gain of the ink switch":32s} real against near {a} | control far against near {b}\nTHE LINEAR TABLES ALONE, x\n{"gain of the ink switch":32s} real against near 0.900 [0.800, 0.950] | control far against near 0.500 [0.400, 0.600]\n'
        r = [word(p('0.700 [0.600, 0.800]', '0.500 [0.400, 0.600]'))[0] == 0, word(p('0.700 [0.500, 0.800]', '0.500 [0.400, 0.600]'))[0] == 3, word(p('0.700 [0.600, 0.800]', '0.620 [0.510, 0.700]'))[0] == 3, word('x')[0] == 4, word(p('0.700 [0.600, 0.800]', '0.500 [0.400, 0.600]', '270 letters never taught, 39 places'))[0] == 4]; print(r); sys.exit(not all(r))
    c, w = word(open(sys.argv[1]).read()); print(w); sys.exit(c)
