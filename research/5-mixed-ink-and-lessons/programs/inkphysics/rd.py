"""rd.py: one window of a stored pack, read by its bytes (no memory map: mapped pages would count as this program's memory)."""
import numpy as np
_h={}
def win(f,i):
    if f not in _h:
        with open(f,'rb') as h: v=np.lib.format.read_magic(h); s,o,d=(np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0)(h); assert not o; _h[f]=(s,d,h.tell())
    s,d,a=_h[f]; n=int(np.prod(s[1:])); assert 0<=i<s[0]
    with open(f,'rb') as h: h.seek(a+i*n*d.itemsize); return np.fromfile(h,d,n).reshape(s[1:])
if __name__=='__main__':
    f='DISK/Prizes/atra9/new0841a/v.npy'; print((win(f,3)==np.load(f,mmap_mode='r')[3]).all(),win(f,3).shape)
