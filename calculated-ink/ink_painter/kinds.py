"""The measured kinds of ink that come with the painter.

Each of the 887 entries is one real stroke of an open scroll, and holds only what
ink DID to its papyrus there: the change of the fine pattern's statistics, and the
grey by depth. No pixel of a scan, no outline and no letter is in these files.
`places.csv` says which public segment each one was measured on.
"""
import glob
import os

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kinds")
UPPER = np.triu_indices(17)


class Kinds:
    """scroll     the scroll of each stroke
    grey       ink less the bare papyrus beside it, by depth [n, 13]
    rough      how rough the bare papyrus beside it is (one number)
    mean_ink, mean_bare    statistics of a scroll's ink and bare papyrus
    mean_grey  a scroll's middle grey by depth"""

    def __init__(self, folder=HERE):
        z = np.load(os.path.join(folder, "means.npz"))
        self.scroll = z["scroll"].astype(str)
        self.grey, self.rough, self._scale = z["grey"], z["rough"], z["scale"]
        self.scrolls = [str(s) for s in np.unique(self.scroll)]
        self.mean_ink = {s: z[f"ink_{s}"].astype(np.complex128) for s in self.scrolls}
        self.mean_bare = {s: z[f"bare_{s}"].astype(np.complex128) for s in self.scrolls}
        self.mean_grey = {s: z[f"grey_{s}"] for s in self.scrolls}
        files = sorted(glob.glob(os.path.join(folder, "changes_*.npy")))
        self._part = [np.load(f, mmap_mode="r") for f in files]
        self._at = [(a, b) for a, p in enumerate(self._part) for b in range(len(p))]
        if len(self._at) != len(self.scroll):
            raise ValueError(f"{folder}: {len(self._at)} changes for {len(self.scroll)} strokes; is a file missing?")

    def __len__(self):
        return len(self.scroll)

    def own_change(self, k):
        """What is special in stroke k: its change less its scroll's mean change
        (logarithm, [24, 13, 17, 17])."""
        a, b = self._at[k]
        q = np.asarray(self._part[a][b]).astype(np.float64) * self._scale[k] / 127
        A = np.zeros(q.shape[:2] + (17, 17), np.complex128)
        A[..., UPPER[0], UPPER[1]] = q[..., 0] + 1j * q[..., 1]
        low = np.conj(np.swapaxes(A, -1, -2))
        i = np.arange(17)
        A = A + low
        A[..., i, i] = A[..., i, i].real / 2
        return A


def save(folder, scroll, grey, rough, changes, mean_ink, mean_bare, mean_grey, parts=1):
    """Write a set of kinds. changes: [n, 24, 13, 17, 17], complex Hermitian."""
    os.makedirs(folder, exist_ok=True)
    U = np.asarray(changes)[..., UPPER[0], UPPER[1]]
    U = np.stack([U.real, U.imag], -1)
    write(folder, scroll, grey, rough, U, mean_ink, mean_bare, mean_grey, parts)


def write(folder, scroll, grey, rough, upper, mean_ink, mean_bare, mean_grey, parts=1):
    scale = np.abs(upper).reshape(len(upper), -1).max(1).astype(np.float32)
    for a, i in enumerate(np.array_split(np.arange(len(upper)), parts)):
        q = np.rint(upper[i] / scale[i][:, None, None, None, None] * 127).astype(np.int8)
        np.save(os.path.join(folder, f"changes_{a}.npy"), q)
    np.savez_compressed(
        os.path.join(folder, "means.npz"), scroll=np.asarray(scroll), grey=np.asarray(grey, np.float32),
        rough=np.asarray(rough, np.float32), scale=scale,
        **{f"ink_{s}": np.asarray(v, np.complex64) for s, v in mean_ink.items()},
        **{f"bare_{s}": np.asarray(v, np.complex64) for s, v in mean_bare.items()},
        **{f"grey_{s}": np.asarray(v, np.float32) for s, v in mean_grey.items()})
