"""
predict (the P5 / P6-E1 k = 0 contract: predict(sv[6:23]) -> float16 p1_k+0.npy; 512 tiles, stride 256, Hann). Only change: the device and thread
"""
import sys, os, types, hashlib
import numpy as np, torch, torch.nn.functional as F
P1GEOM = 'LABS/READERWORK/ds/p1_geom.py'; P1GEOM_MD5 = 'ba865fd9b16f60ebae77c2926020de84'
V = os.environ.get('VSRC', 'TMP')
CK = 'DATA/research/gp_pilot/regrow/DESIGN_1128/AHX/ideas_1203/O69/cloud_ink/ds_base/argus-v3.pth'; CK_MD5 = 'c327c263f9c35c075ea6997996087809'
net = dev = HANN = None
def load(device='cpu', threads=6):
    global net, dev, HANN
    torch.set_num_threads(int(threads)); dev = torch.device(device)
    _p = types.ModuleType('vesuvius'); _p.__path__ = [os.path.join(V, 'vesuvius')]; sys.modules['vesuvius'] = _p
    from vesuvius.ink_detection.models.checkpoint import load_checkpoint, config_from_checkpoint
    from vesuvius.ink_detection.models.model import make_model
    h = hashlib.md5()
    with open(CK, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''): h.update(c)
    assert h.hexdigest() == CK_MD5, 'argus3 weights md5'
    PL = load_checkpoint(CK); net = make_model(config_from_checkpoint(PL)); print(net.load_state_dict(PL['model'], strict=True), flush=True); net = net.float().to(dev).eval()
    HANN = torch.from_numpy(np.outer(np.hanning(514)[1:-1], np.hanning(514)[1:-1]).astype(np.float32)).to(dev)
def check_verbatim():
    s = open(P1GEOM).read(); assert hashlib.md5(s.encode()).hexdigest() == P1GEOM_MD5, 'p1_geom.py md5'
    mine = open(os.path.abspath(__file__)).read(); a, b = mine.rindex('# >>> VERBATIM p1_geom.py\n') + 26, mine.rindex('# <<< VERBATIM')
    blk = s[s.index('def norm(x):'):s.index('def tilt(')]; assert mine[a:b] == blk.replace(HANN_LINE, ''), 'verbatim block differs from p1_geom.py'
    return True
HANN_LINE = 'HANN = torch.from_numpy(np.outer(np.hanning(514)[1:-1], np.hanning(514)[1:-1]).astype(np.float32)).to(dev)\n'   # moved into load() (needs dev)
#
def norm(x):
    lo, hi = np.percentile(x, [1, 99]); c = np.clip(x, lo, hi); med = np.median(c); mad = np.median(np.abs(c - med)) * 1.4826
    return ((c - med) / max(mad, 1e-6)).astype(np.float32)
def fwd(x):
    o = net(x); o = o['ink'] if isinstance(o, dict) else o
    if o.dim() == 5: o = o[:, :, 0] if o.shape[2] == 1 else o.mean(2)
    if o.shape[-2:] != x.shape[-2:]: o = F.interpolate(o, size=x.shape[-2:], mode='bilinear', align_corners=False)
    return o
@torch.no_grad()
def predict(st):   # st (17, H, W) float32 = the model's input stack; = train_v8 predict
    H, W = st.shape[1:]; acc = torch.zeros(H, W, device=dev); wsum = torch.zeros(H, W, device=dev)
    for y0 in range(0, H - 512 + 1, 256):
        for x0 in range(0, W - 512 + 1, 256):
            xt = torch.from_numpy(norm(st[:, y0:y0 + 512, x0:x0 + 512]))[None, None].to(dev)
            pr = torch.sigmoid(fwd(xt)[0, 0].float()); acc[y0:y0 + 512, x0:x0 + 512] += pr * HANN; wsum[y0:y0 + 512, x0:x0 + 512] += HANN
    return (acc / wsum.clamp(min=1e-6)).cpu().numpy()
#
