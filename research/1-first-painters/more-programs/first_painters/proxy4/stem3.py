"""A3's 3D-stem reader: local 3D stem + the frozen 2D U-Net body (px.build_net). The stem has the operations of LocalDepthFusionStem in the public ink_9um recipe (ScrollPrize villa, ink_detection/models/hybrid_3d2d.py 0d503903, config aligned21_hybrid_3d2d.json 74b8de4d), written again here so that no third-party file leaves the Mac; test_stem3.py shows equal outputs for equal weights. 8 channels instead of 16 (PROPOSAL_A3_v3.md section 1). villa is MIT licensed; its notice travels with this file as LICENSE_villa.txt.
add(px, a2) adds the networks 'HS' and 'HL' (stem + body of width S / L) next to a2's 'S' and 'L'; the frozen files are not changed."""
import torch, torch.nn as nn
C = 8
def full_precision():
    """PyTorch runs CUDA convolutions in TF32 by default on 3090 / 4090 (not on T4, MPS, CPU). Off on every device, asserted, recorded (the checker, 15 Dec 22:46)."""
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False; return precision()
def precision():
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32 and not torch.is_autocast_enabled(), 'REFUSED: not full precision'; return dict(cudnn_tf32=False, matmul_tf32=False, autocast=False)
def dtypes(m):
    """parameter types of a network; anything but float32 is refused"""
    t = sorted({str(p.dtype) for p in m.parameters()}); assert t == ['torch.float32'], 'REFUSED: not full precision'; return t
class Stem(nn.Module):
    def __init__(s, c=C):
        super().__init__(); s.features = nn.Sequential(nn.Conv3d(1, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(1e-2, inplace=True), nn.Conv3d(c, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(1e-2, inplace=True)); s.attention_logits = nn.Conv3d(c, 1, 1); nn.init.zeros_(s.attention_logits.weight); nn.init.zeros_(s.attention_logits.bias)
    def forward(s, x): h = s.features(x); w = torch.softmax(s.attention_logits(h).float(), 2); return torch.cat([(h * w.to(h.dtype)).sum(2), h.amax(2)], 1)
class Reader3D(nn.Module):
    """input (B,17,H,W) like network S -> logits (B,H,W)"""
    def __init__(s, body): super().__init__(); s.stem = Stem(); f = body.e[0][0]; body.e[0][0] = nn.Conv2d(2 * C, f.out_channels, 3, padding=1, bias=False); s.body = body
    def forward(s, x): return s.body(s.stem(x[:, None]))
def add(px, a2):
    if 'HS' in a2.NETS: return
    plain = px.build_net; px.build_net = lambda ch=(24, 48, 72, 96): Reader3D(plain(tuple(ch[1:]))) if ch[0] == 'stem' else plain(tuple(ch)); a2.NETS.update(HS=('stem',) + a2.NETS['S'], HL=('stem',) + a2.NETS['L'])
