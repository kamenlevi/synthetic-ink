import sys,hashlib,json
p=sys.argv[1]; out=sys.argv[2]; sys.argv=[p]+sys.argv[3:]; t=open(p).read(); k=t.index('COUNTS = {k:'); __file__=p
exec(compile(t[:k]+"\njson.dump([[d['kind'],d['win'],d['st'],d.get('real_uid',''),d.get('k_place',0),int(d['ci']),d['_cy'],d['_cx'],hashlib.md5(d['x'].tobytes()).hexdigest(),d.get('src','')] for d in data],open(%r,'w'))\n"%out,p,'exec'))
