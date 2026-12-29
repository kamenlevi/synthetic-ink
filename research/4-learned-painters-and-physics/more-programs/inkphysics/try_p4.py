"""try_p4.py: the changed lines of judge5.py (layer order by pairs, whole lists) on the made-up files alone"""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import judge5 as J
D=J.load('P4','fakeZ'); print('whole',D['whole'],'(these made-up files hold only every third turned crop: must be False)','turn',round(D['turn'],4),'low',round(D['turn_lo'],4)); o=[]
for w,t,lo in ((True,.03,.01),(True,.03,-.01),(True,.01,.005),(False,0,0)): D.update(whole=w,turn=t,turn_lo=lo); D['order']=(.8,.8+t); W=J.count(D,o.append,lots=1,full=False); print(w,t,lo,'->',W['CALCULATED INK']['w2'],flush=True); 
print(o[0].split('\n')[0][:260])
