"""random input: the reader's own output equals its last layer on the last 24 of the 168 features; one tile twice = identical"""
import sys; sys.argv=['x']; sys.path.insert(0,'LABS/fasteval/code'); import probe as Q
R2,px,a2,torch=Q.frozen(); torch.manual_seed(1); x=torch.randn(2,17,128,128)
for b in Q.BBS:
    n=Q.reader(b,px,a2,torch)
    with torch.no_grad(): h=Q.hyper(n,x,torch); h2=Q.hyper(n,x,torch); z=n(x)
    print(b,tuple(h.shape),'max difference to the reader itself',float((n.body.o(h[:,-24:])[:,0]-z).abs().max()),'twice identical',bool((h==h2).all()))
