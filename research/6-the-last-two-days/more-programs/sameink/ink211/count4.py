"""count4.py JUDGE[+JUDGE] PREFIX FOOD [BESIDE] : count_final.py's count, letter for letter in its sums and draws, for any judge: the mean of five starts, pieces drawn again 400 times, 95 % ranges, the words of A4's table. the test rules: own_PLACE_D G syn90 syn. Control: own_PLACE_B+own_PLACE_C F made must give the first look's numbers again."""
import sys,os,numpy as np; s=open('LABS/sameink/ink211/count_final.py').read(); J_=tuple(sys.argv[1].split('+')); pre,food=sys.argv[2],sys.argv[3]; more=sys.argv[4:]
def once(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
once("J=('own_PLACE_B','own_PLACE_C')",'J='+repr(J_)); once("A211_F{f}_","A211_"+pre+"{f}_",2); once("('own','ownv','made','both')",repr(('own','ownv',food,*more))); once("{'own','ownv','made'}",repr({'own','ownv',food})); once("B['made']",f"B['{food}']",2); once("g('made','own')",f"g('{food}','own')"); once("g('made','ownv')",f"g('{food}','ownv')"); once("made less own ",food+" less own ",3)
once("| PLACE_B {s(P,al[pl==J[0]]):.3f} | PLACE_C {s(P,al[pl==J[1]]):.3f} ","" if len(J_)==1 else "| PLACE_B {s(P,al[pl==J[0]]):.3f} | PLACE_C {s(P,al[pl==J[1]]):.3f} "); sys.argv=['x']; exec(s)
if 'ownv' in F and len(J_)==1: l=float(np.percentile(B['ownv'],2.5)); print('can the place judge (own varied wholly above .55):','YES' if l>.55 else 'NO, so no word',round(l,3))
