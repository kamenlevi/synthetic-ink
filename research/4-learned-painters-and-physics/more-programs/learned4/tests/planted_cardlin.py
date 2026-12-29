"""control of t_cardlin.py: one of the painter's 58 tables (ink, noise level .5) is 2 % too strong; the check must say FAIL and end with code 4"""
import torch, sys; sys.argv = ['x', 'card']; f = 'LABS/learned4/code/t_cardlin.py'; L = torch.load
def bad(p, **k): z = L(p, **k); z['M']['W'] = z['M']['W'].clone(); z['M']['W'][1, 17] *= 1.02; return z
torch.load = bad; exec(compile(open(f).read(), f, 'exec'), {'__name__': '__main__'})
