"""Report-only helper for bm_replay.py: loads a gen_v07dev source with the in-memory compose hook of surf_check.py (per placement: blk, B_t, w, a R, mask)."""
import types
def load_hooked(path):
    s = open(path).read()
    def rep(s, a, b): assert s.count(a) == 1, a; return s.replace(a, b)
    A = "                        if RW1: out[:, y0:y0 + h, x0:x0 + w] = blk + wv * (Bt - blk) + a * Rw * sc"
    s = rep(s, A, "                        HK.append(dict(blk=blk.copy(), Bt=Bt, wv=wv[0].copy(), aR=(a * Rw).astype('float32'), mk=mk))\n" + A)
    s = rep(s, "    cfg = cfg_full(cfg); assert cfg.get('bank_index_md5')", "    HK.clear(); cfg = cfg_full(cfg); assert cfg.get('bank_index_md5')")
    m = types.ModuleType('gen_hooked'); m.__file__ = path; m.HK = []; exec(compile(s, path, 'exec'), m.__dict__); return m
