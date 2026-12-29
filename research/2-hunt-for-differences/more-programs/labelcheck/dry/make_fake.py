"""made-up input only (no data): known offsets, to test analyze.py's logic"""
import json, numpy as np
S6=[(dy,dx) for dy in range(-6,7) for dx in range(-6,7)]; rng=np.random.default_rng(1)
def bump(t,a=.1,sig=2.5,noise=.02): return [a*np.exp(-((dy-t[0])**2+(dx-t[1])**2)/(2*sig**2))+noise*rng.normal() for dy,dx in S6]
T=(-1,-2); R=[]
for i in range(449):
    pl=f'P{i%34}'; iso=bool(i%9<5)
    R.append(dict(place=pl,iso=iso,valid_K=1.,sf=bump(T),sfp=bump((T[0]+2,T[1]-3)),sf_mn=bump(T),sf_pl=bump((0,0),a=0),cen_off=[-.3+.5*rng.normal(),-.6+.5*rng.normal()],
      edge6=[list(.1*np.exp(-np.arange(9)/4)+.01*rng.normal(size=9)) for _ in S6],ring6=[.013]*169,prof=list(.05*np.exp(-(np.arange(17)-9.)**2/4)+.01*rng.normal(size=17)),zpk=9,s_mr=8.+rng.normal(),s_h=8.+3*rng.normal(),s=8.3))
V=[dict(place=f'W{i%50}',sf=bump((0,0),a=.15),sfp=bump((2,-3),a=.15)) for i in range(600)]
json.dump(dict(code='FAKE',n=300,S6=S6,plant=[2,-3],real=R,real_drop={},syn=V),open('dry/FAKE.json','w'))
