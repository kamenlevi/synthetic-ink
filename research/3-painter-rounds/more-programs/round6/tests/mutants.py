"""mutants.py SIDE: can small.py fail? Each broken copy of dv.py (one fault each) goes through small.py, which must end with exit code 1 and name a check. One process at a time. Copies lie in tests/_mutants, never beside the real one."""
import subprocess,sys,os,re,time; H='LABS/round6'; s=sys.argv[1]; pick=sys.argv[2:]; src=open(f'{H}/dv.py').read(); os.makedirs(f'{H}/tests/_mutants',exist_ok=True); bad=[]
w="D2[v] += fe3_dv(B, k, X15.supp(K), sg, K, p, X15)"
M=dict(no_crop_seed=("**(dict(crop=p.get('crop', p['ci'])) if getattr(MODS['Ci'], 'CROP', False) else {})","**{}"), four_times=(w,"D2[v] += 4 * fe3_dv(B, k, X15.supp(K), sg, K, p, X15)"), darkens=(w,"D2[v] -= fe3_dv(B, k, X15.supp(K), sg, K, p, X15)"),
 too_deep=(w,"D2[v] += np.roll(fe3_dv(B, k, X15.supp(K), sg, K, p, X15), 4, 0)"), cut_parts=("E2 = [k_ & ~cv2.dilate(l_.astype(np.uint8), el).astype(bool) if l_.any() else k_ for k_, (_, l_) in zip(K2, F)]","E2 = [k_.copy() for k_ in K2]"), blanks_8px=("bf = bare_far(s.lab[w], ty, tx, 24) & full","bf = bare_far(s.lab[w], ty, tx, 8) & full"),
 swapped=("L2[0][q] = 1; a = take","L2[1][q] = 1; a = take"), cap_ignored=("L2[v][some(fl(E2[v]), cap)] = 1","L2[v][some(fl(E2[v]), 0)] = 1"))
for n,(o,x) in M.items():
    if pick and n not in pick: continue
    src.count(o)==1 or sys.exit(f'{n}: text found {src.count(o)} x'); f=f'{H}/tests/_mutants/dv_{n}.py'; open(f,'w').write(src.replace(o,x)); t=time.time(); r=subprocess.run([sys.executable,'-B',f'{H}/tests/small.py',s],env=dict(os.environ,DV6=f,OUTTAG='mutant'),capture_output=True,text=True); q=re.findall(r'^. (\(\w+\)[^:]*): (?:.*: )?FAIL',r.stdout,re.M); err=r.stderr.strip().split('\n')[-1][:160]; ok=r.returncode!=0; print(f"{s} {n}: {'CAUGHT' if ok else 'NOT CAUGHT'} by {q or err}; {time.time()-t:.0f} s",flush=True); ok or bad.append(n)
print(f"{s} DONE {'ALL CAUGHT' if not bad else 'NOT CAUGHT '+str(bad)}"); sys.exit(1 if bad else 0)
