"""gain2.py: made ink on top of 300 crops of real strokes: (38 + real + kind) less (38 + real); same drawing again of windows and draws as kinds.py"""
import sys; sys.argv = ['x', 'JUDGE2']; exec(open('LABS/ownink/kinds.py').read().split('for k in sys.argv[1:]')[0])
for k in ('paint_x_38_{s}', 'dress_fit1'): word('on top of 38 + real: ' + k, np.array([g(f'place_x_38_{s},place_x_600_{s},' + k.format(s=s)) - g(f'place_x_38_{s},place_x_600_{s}') for s in S]))
a = lambda k: np.array([g(f'place_x_38_{s},' + k.format(s=s)) for s in S])
word('dressed less raw 0841', a('dress_fit1') - a('other_new0841a_1'))
