""""""
import sys, time, os; sys.path.insert(0, 'LABS/first_painters/code/proxy4'); sys.argv = ['night.py']; import night as N
for j in ('a3-repaint-m0', 'a3-repaint-m1'): open(f'{N.N}/{j}.launched', 'a').close()
t = time.time(); J = 'a3-repaint-m0'
while time.time() - t < 7200:
    if any(f' POD_START {J} ' in l for l in N.disp()): print('started'); break
    N.retry(J, 300); time.sleep(20)
else: print('still no free 4090 after 2 h')
