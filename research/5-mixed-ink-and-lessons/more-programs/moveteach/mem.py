import sys, resource; sys.path[:0]=['LABS/moveteach/code','LABS/first_painters/code/proxy']
import ctypes, os, mt, own as O
def fp(): b=ctypes.create_string_buffer(512); ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(),2,b); return int.from_bytes(b.raw[72:80],'little')/1e9
rss=lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9
m=mt.Mix(511,O.Nothing(),O.bare_rule(),None,'A'); print('built: footprint',round(fp(),2),'GB, resident peak',round(rss(),2))
for k in range(12): m.at(k)
print('12 batches: footprint',round(fp(),2),'GB, resident peak with mapped file pages',round(rss(),2))
