"""check5.nn_dist's number, computed with Fourier transforms instead of grouped convolutions: for every query patch (17, 12, 12), in 8 orientations, the largest normalised correlation with any same-size patch of the windows; distance = sqrt(2 (1 - r)). Same formula and normalisation, float32. The 8 orientations are put on the query. Windows go through in groups of 8, so memory stays near 2 GB."""
import numpy as np, torch
def nn_dist(Q, sv, KP=12, group=8, say=None, threads=6):
    torch.set_num_threads(threads); q = torch.from_numpy(np.stack(Q).astype(np.float32)); q = q - q.mean((2, 3), keepdim=True); q = q / q.flatten(1).norm(dim=1)[:, None, None, None].clamp(min=1e-6); n, NL = len(q), q.shape[1]; O = torch.cat([torch.rot90(z, k, (2, 3)) for z in (q, q.flip(3)) for k in range(4)]); best = torch.full((len(O),), -1.); one = torch.ones(NL, 1, KP, KP)
    for g in range(0, len(sv), group):
        F, V = [], []
        for x in sv[g:g + group]:
            a = torch.from_numpy(np.array(x, np.float32)) - 110; H = a.shape[-1]; c = torch.nn.functional.conv2d; V.append(1 / (c(a[None] ** 2, one, groups=NL) - c(a[None], one, groups=NL) ** 2 / KP ** 2).sum(1).clamp(min=1).sqrt()[0]); a = a - a.mean((1, 2), keepdim=True); F.append(torch.fft.rfft2(a))          # taking a layer's mean off changes nothing: each query layer has mean 0
        F, V = torch.stack(F), torch.stack(V)
        for i in range(0, len(O), 4): f = torch.fft.rfft2(O[i:i + 4], s=(H, H)).conj(); r = torch.fft.irfft2(torch.einsum('wlyx,qlyx->qwyx', F, f), s=(H, H))[..., :H - KP + 1, :H - KP + 1]; best[i:i + 4] = torch.maximum(best[i:i + 4], (r * V).flatten(1).amax(1))
        if say: say(g + group)
    return np.sqrt(np.maximum(2 * (1 - best.reshape(8, n).amax(0).numpy()), 0))
