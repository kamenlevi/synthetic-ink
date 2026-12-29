"""half.py TAUGHT OUT [SHARE] (lab copy): the net between the winner's start and a taught one: (1 - share) start + share taught, share .5. Same names and shapes, 32 bit -> md5"""
import os, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import trainw_69e7 as M
def mix(start, taught, out, q=.5):
    A, B = M.Stored(start), M.Stored(taught); assert list(sorted(A.keys())) == sorted(B.keys()) and all(A.H[k]['shape'] == B.H[k]['shape'] for k in A.keys()), 'other names or shapes'
    class Lazy(dict):
        def items(s): return ((k, A[k].lerp(B[k], q)) for k in A.keys())
        def values(s): return (v for _, v in s.items())
    return M.write_weights(out, Lazy(), dict(what=f'{1 - q} start + {q} taught', taught=os.path.basename(taught)))
if __name__ == '__main__': print(mix('DISK/num_studio/gh/studio-softloss-20261023-ema.safetensors', sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else .5))
