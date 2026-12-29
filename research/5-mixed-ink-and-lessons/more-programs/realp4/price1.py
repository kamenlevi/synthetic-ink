""""""
import math
def one(n,win,runs=3,sec=.048):
    tr=runs*sec*19200/60; gb=win*.0723+3; b,s=gb*1000/180/60,gb*1000/90/60; e=14+3+b+win*1.5/11/60*.3+tr+5; w=14+5+1.1*(s+1.1*tr)+10+5; L=win*5.77; d=19200*8*.37*(.641 and 1); seen=L*(1-math.exp(-30530/L)); print(f'{n:28s} {win:5d} windows {gb:4.0f} GB, letters {L+238:6.0f} = {(L+238)/238:4.0f}x offered, {(seen+238)/238:3.0f}x seen, training {tr:3.0f} min, machine {e:3.0f} / {w:3.0f} min, ${e*.89/60+.2:.2f} likely, ${w*.89/60+.4:.2f} worst')
for n,w in (('33x',1300),('64x',2600),('80x',3300),('128x',5200)): one(n,w)
one('PUBS x4 + 64x x3 together',2600,7)
one('REAL64: P0 + R64, 3 starts',2600,6)
