"""shift.py : the judge. Do the bank's ink labels lie where the net sees ink? Best shift between the winner's answers (the strangers at home, stored) and the labels; the same for the painted strokes (their outline is exact by making)"""
import glob, json, numpy as np, cv2
D='DISK/Prizes/PAINTER11/'; BK='DISK/Prizes/SAMEINK/BANK_CLEAN/'; W='LABS/checks/work/'
a=np.load('LABS/sameink/run/look12_out.npy',mmap_mode='r'); J=json.load(open(W+'look0211/ink211/LIST_4fb.json')); R=np.load(BK+'R.npy',mmap_mode='r'); wn=np.load(BK+'D.npz')['win'].astype(str); n=150
z=[np.load(f) for f in sorted(glob.glob(D+'LOOK_[0-9].npz'))]; o=np.argsort(np.concatenate([q['n'] for q in z])); m=np.concatenate([q['m'] for q in z])[o]
S=range(-16,17,2)
def field(P,L):
    """mean over windows of the correlation of answer P (96 px inner) with label L (160 px) moved by dy, dx"""
    C=np.zeros((len(S),len(S))); k=0
    for p,l in zip(P,L):
        p=np.asarray(p,np.float32); 
        if not np.isfinite(p).all(): continue
        p=(p-p.mean())/(p.std()+1e-6); l=l.astype(np.float32)
        if l[32:128,32:128].mean()<.05: continue
        for i,dy in enumerate(S):
            for j,dx in enumerate(S): q=l[32-dy:128-dy,32-dx:128-dx]; C[i,j]+=(p*(q-q.mean())).mean()/(q.std()+1e-6)
        k+=1
    return C/k,k
def say(t,C,k): i,j=np.unravel_index(C.argmax(),C.shape); print(f'{t}: {k} windows, best shift of the label dy {S[i]:+d} dx {S[j]:+d} px, r {C[i,j]:.3f}; at no shift {C[len(S)//2,len(S)//2]:.3f}')
row=np.array(J['row']); L=[(np.asarray(R[q])==1) for q in row]; C,k=field([a[3*n+s] for s in range(len(row))],L); say('strangers at home',C,k); print(np.array2string(C[::2,::2],precision=2,suppress_small=True))
seg=np.array([wn[q].split('|')[0] for q in row])
for s in np.unique(seg):
    i=np.flatnonzero(seg==s)
    if len(i)>=25: C,k=field([a[3*n+q] for q in i],[L[q] for q in i]); say('  piece '+s,C,k)
C,k=field([a[s] for s in range(n)],list(m)); say('painted, spread',C,k)
