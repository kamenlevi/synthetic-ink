import sys; r=int(sys.argv[1]); sys.argv=['x','none']; exec(open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0])
import torch, resource; torch.set_num_threads(1); sys.path.insert(0,'LABS/first_painters/code/proxy4'); import a3data as A3, stem3; cg5, px, a2, rn = A3.frozen(); stem3.add(px, a2); m = px.build_net(a2.NETS['HS']).eval()          # RANDOM weights: time and memory only, no real reader
S=side(); q=tabs(); a=b=0.
for i in S.J[:3]: t=time.time(); n,V,full,k,Kc,cov=crops(S,i,q,r); a+=time.time()-t; t=time.time(); score(m,px.smooth,V,n,full,S.st[S.win[i]],k,Kc); b+=time.time()-t
print(f'round {r}: {len(n)} arms, crops {a/3:.1f} s a letter, one reader {b/3:.1f} s a letter -> chunk of 40 x 3 readers {40*(a/3+b)/60:.0f} min; peak GB {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f}')
