"""lab p4mirror mlog.py: (258) 16dd191e section 5 logging for the mirror trainers. LogPool, Stop and logged_train are COPIED LINE FOR LINE from the painter lab train3p4fl.py 29ac917a (its L18-42; the checker can diff the block).
LogPool wraps the batch source outermost (after C.Ahead) and logs md5 / float64 sum / shape / dtype of x and y for the first n batches; logged_train reads each step loss at backward; Stop ends after --stop-after steps."""
import hashlib
import numpy as np
class LogPool:
    """returns the source's batches unchanged; logs md5 / float64 sum of the first n"""
    def __init__(s, src, n): s.src, s.n, s.rows = src, n, []
    def batch(s, rng):
        b = s.src.batch(rng)
        if len(s.rows) < s.n:
            x, y = np.asarray(b[0]), np.asarray(b[1])
            s.rows.append(dict(k=len(s.rows), x_md5=hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest(), x_sum=float(x.astype(np.float64).sum()), x_shape=list(x.shape), x_dtype=str(x.dtype),
                               y_md5=hashlib.md5(np.ascontiguousarray(y).tobytes()).hexdigest(), y_sum=float(y.astype(np.float64).sum()), y_shape=list(y.shape), y_dtype=str(y.dtype)))
        return b
class Stop(Exception): pass
def logged_train(a2, torch, n, stop):
    """a2.train with the batch source wrapped and the step loss read at backward; raises Stop after `stop` steps when stop is set"""
    orig = a2.train
    def train(pool, net, seed, steps, device):
        lp = LogPool(pool, n); losses = []; ob = torch.Tensor.backward
        def bw(self, *x, **k):
            if len(losses) < n: losses.append(float(self.detach()))
            r = ob(self, *x, **k)
            if stop and len(losses) >= stop: raise Stop()
            return r
        torch.Tensor.backward = bw
        try: return orig(lp, net, seed, steps, device), lp.rows, losses
        except Stop: return None, lp.rows, losses
        finally: torch.Tensor.backward = ob
    return train
