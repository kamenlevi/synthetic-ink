D='LABS/sameink/ink211/'; s=open(D+'lay8.py').read()
def once(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a[:90]); s=s.replace(a,b)
s=s.replace('"""lay7.py : as lay6,','"""lay9.py : as lay8, but UNDER THE LABEL ONLY SURE INK: a piece counts there only where its own label says ink; its halo (W px round the label) is used outside our outline alone. In lay7 and lay8 halo could lie under our label and be called ink.\nlay7.py : as lay6,',1)
# sure ink of a piece = its own label (the bank keeps it 2 px narrower)
once("def cover_by(D,left,pool,E,r,least,top=5):","su=lambda R:dil(R==1,2)\ndef cover_by(D,left,pool,E,r,least,top=5):")
once("np.fft.rfft2(K.turn(er(np.asarray(D.R[b])),v)[::2,::2]","np.fft.rfft2(K.turn(su(np.asarray(D.R[b])),v)[::2,::2]")
once("def frame(D,j,b,v,dy,dx,ff,lv,E,shape):","def frame(D,j,b,v,dy,dx,ff,lv,E,shape,m=None):")
once("I=P(er(Rb))&ok;","I=P(er(Rb))&ok; I=((P(su(Rb))&m)|(I&~m))&ok if m is not None else I;")
i=s.rindex("def make(kind,tag"); h,t=s[:i],s[i:]
def tone(a,b,n=1):
    global t
    assert t.count(a)==n,(t.count(a),a[:90]); t=t.replace(a,b)
tone("me=dil(m,W0) if W0 else m; want=dil(me,OUT+3)&full; core=dil(me,2)&full;","me=dil(m,W0) if W0 else m; want=dil(me,OUT+3)&full; core=m&full; Ij=((su(R)&m)|(er(R)&~m))&full;")
tone("ff,lv,E,m.shape)","ff,lv,E,m.shape,m)",t.count("ff,lv,E,m.shape)"))
tone("while (dil(me,2)&full&~g2).sum()>.03*me.sum() and n2<6:","while (m&full&~g2).sum()>.03*m.sum() and n2<8:")
tone("cb=cover_by(D,dil(me,2)&full&~g2,","cb=cover_by(D,m&full&~g2,")
tone("while (core&~got).sum()>.03*core.sum() and n<5:","while (core&~got).sum()>.03*core.sum() and n<7:")
s=h+t; open(D+'lay9.py','w').write(s); import ast; ast.parse(s); print('lay9 reads')
