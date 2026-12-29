import sys; sys.path.insert(0, 'LABS/first_painters/loop/ft/r5'); import read_r5 as R
S, sh, q, seed = map(float, sys.argv[1:]); f = R.worlds(R.layout(), 12000, share=sh, q=q, S=S, seed=int(seed))[0]; print(f'start noise {S}, reader share {sh}, shared luck {q}, fresh draws {int(seed)}: any false BETTER {100*f:.2f} % (+- {196*(f*(1-f)/12000)**.5:.2f})')
