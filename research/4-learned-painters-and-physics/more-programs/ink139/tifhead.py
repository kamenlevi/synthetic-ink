import sys,json,struct; sys.path.insert(0,'LABS/ink139/code'); from s3 import *; from concurrent.futures import ThreadPoolExecutor as T
P='LABS/ink139/pub/'; D=json.load(open(P+'PIECES.json'))
S={s['seg']:s for s in json.load(open('LABS/READERWORK/ds/SPLIT.json'))['segments'] if s['sample']=='PHerc0139' and s['seg'] in D}
def head(k):
    b=get(k,0,65535); e='<' if b[:2]==b'II' else '>'; v=struct.unpack(e+'H',b[2:4])[0]; big=v==43
    off=struct.unpack(e+('Q' if big else 'I'),b[8:16] if big else b[4:8])[0]; q=get(k,off,off+4095); n=struct.unpack(e+('Q' if big else 'H'),q[:8 if big else 2])[0]; o={}
    for i in range(n):
        a=(8 if big else 2)+i*(20 if big else 12); t,ty=struct.unpack(e+'HH',q[a:a+4]); c=struct.unpack(e+('Q' if big else 'I'),q[a+4:a+(12 if big else 8)])[0]; r=q[a+(12 if big else 8):a+(20 if big else 12)]; o[t]=(ty,c,struct.unpack(e+{3:'H',4:'I',16:'Q'}.get(ty,'I'),r[:{3:2,4:4,16:8}.get(ty,4)])[0])
    return {n_:o.get(t) for n_,t in (('W',256),('H',257),('comp',259),('rps',278),('tw',322),('th',323),('stripoff',273),('tileoff',324))}
def f(s): return s,{k:head(S[s][k]) for k in ('t1','t24')}
for s,h in T(6).map(f,D): a=json.load(open(P+s+'/sv9.json'))['shape'][1:]; print(s,'sv9',a,'sv1',json.load(open(P+s+'/sv1.json'))['shape'][1:],'| t1',h['t1']['H'][2],h['t1']['W'][2],'| t24',h['t24']['H'][2],h['t24']['W'][2],h['t1'] if s.endswith('115000001') else '')
