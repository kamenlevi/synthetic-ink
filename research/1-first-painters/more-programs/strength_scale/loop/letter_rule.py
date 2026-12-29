"""lab loop letter rule (LOOP_DESIGN.md Part A), as pure functions on arrays. Report-only.
No file I/O here: callers pass maps and masks. Constants are arguments; their filed values live in the run config.

Units: pixels on a rendered sheet; 'z' = row axis (scroll axis), 'u' = column axis (along the sheet).
"""
import numpy as np
from scipy import ndimage as ndi

EIGHT = np.ones((3, 3), bool)


def eligible(valid, protected, train_dist_vox, edge_px=32, gap_vox=16):
    """A2: valid surface, >= edge_px from the render edge / invalid pixels (seams), outside protected papyrus
    and buffers (protected already includes its buffers), and >= gap_vox from every training crop box
    (train_dist_vox = per-pixel 3D distance to the nearest training box, inf if none)."""
    valid = np.asarray(valid, bool)
    inner = ndi.binary_erosion(np.pad(valid, 1, constant_values=False), structure=EIGHT,
                               iterations=int(edge_px))[1:-1, 1:-1] if edge_px > 0 else valid
    return inner & ~np.asarray(protected, bool) & (np.asarray(train_dist_vox, float) >= gap_vox)


def threshold(p, null_mask, alpha=0.01, min_px=20000):
    """A4-A5: t = (1 - alpha) quantile of the map over null half A; None = NO NULL."""
    v = np.asarray(p, float)[np.asarray(null_mask, bool)]
    v = v[np.isfinite(v)]
    if v.size < min_px:
        return None
    return float(np.quantile(v, 1.0 - alpha))


def units(p, t, mask, a_min_px):
    """A6: 8-connected components of {p >= t} inside mask with area >= a_min_px.
    Returns (label image with 1..n, areas[n], scores[n] = sum(p - t))."""
    p = np.asarray(p, float)
    hot = (p >= t) & np.asarray(mask, bool) & np.isfinite(p)
    lab, n = ndi.label(hot, structure=EIGHT)
    if n == 0:
        return np.zeros_like(lab), np.zeros(0, int), np.zeros(0)
    idx = np.arange(1, n + 1)
    areas = ndi.sum(np.ones_like(p), lab, idx).astype(int)
    scores = ndi.sum(np.where(hot, p - t, 0.0), lab, idx)
    keep = areas >= a_min_px
    remap = np.zeros(n + 1, int)
    remap[idx[keep]] = np.arange(1, keep.sum() + 1)
    return remap[lab], areas[keep], scores[keep]


def unit_bar(null_scores_A, q=0.95, min_units=20):
    """A7: the FOUND bar = the q quantile of the unit scores on null half A; None (NO NULL) if half A has fewer
    than min_units units. v0 set the bar on the same null units it then counted, so the null almost never counted
    against itself (self-test: blind readers read EXCESS 7 of 40); the split null removes that in-sample bias."""
    ns = np.asarray(null_scores_A, float)
    if ns.size < min_units:
        return None
    return float(np.quantile(ns, q))


def found(scores, bar):
    """A7: FOUND = unit score above the bar from null half A."""
    return np.asarray(scores, float) > bar


def split_null(place_ids):
    """A4: fixed split of the null places into half A (sets t and the bar) and half B (out-of-sample null rate):
    places sorted by id, alternating. Returns (A_ids, B_ids)."""
    ids = sorted(set(place_ids))
    return set(ids[0::2]), set(ids[1::2])


def excess(found_per_place, area_cm2_per_place, null_found_per_place, null_area_cm2_per_place,
           draws=2000, seed=9101, level=0.95, perms=10000, alpha=0.025):
    """A8: EXCESS = FOUND units per cm2 of the read places minus FOUND units per cm2 of null half B.
    DECIDED by a one-sided place permutation test (read vs null-B place labels exchanged; p < alpha -> EXCESS).
    The joint place bootstrap range is printed only: with 8-10 places it under-covered (self-test: blind readers
    read EXCESS 17 of 200 at a nominal 2.5 %), which the permutation test does not rely on."""
    f, a = np.asarray(found_per_place, float), np.asarray(area_cm2_per_place, float)
    nf, na = np.asarray(null_found_per_place, float), np.asarray(null_area_cm2_per_place, float)
    if f.size == 0 or a.sum() <= 0 or nf.size == 0 or na.sum() <= 0:
        return None
    pt = f.sum() / a.sum() - nf.sum() / na.sum()
    rng = np.random.default_rng(seed)
    k = rng.integers(0, f.size, size=(draws, f.size))
    kn = rng.integers(0, nf.size, size=(draws, nf.size))
    bs = f[k].sum(1) / np.maximum(a[k].sum(1), 1e-12) - nf[kn].sum(1) / np.maximum(na[kn].sum(1), 1e-12)
    lo, hi = np.quantile(bs, [(1 - level) / 2, 1 - (1 - level) / 2])
    F, A = np.concatenate([f, nf]), np.concatenate([a, na])
    n1 = f.size
    order = np.argsort(rng.random((perms, F.size)), axis=1)
    g1 = order[:, :n1]
    g2 = order[:, n1:]
    st = F[g1].sum(1) / np.maximum(A[g1].sum(1), 1e-12) - F[g2].sum(1) / np.maximum(A[g2].sum(1), 1e-12)
    p = float((1 + np.sum(st >= pt - 1e-12)) / (1 + perms))
    word = 'EXCESS' if p < alpha else 'NOTHING BEYOND THE NULL'
    return {'excess_per_cm2': float(pt), 'p_perm': p, 'range_print_only': [float(lo), float(hi)], 'word': word,
            'places': int(f.size), 'null_places': int(nf.size)}


def confirmed(finder_lab, finder_found, confirmer_found_mask, r_px=4, min_frac=0.5):
    """A9: a FOUND finder unit is CONFIRMED if at least min_frac of its pixels lie within r_px of the confirmer's FOUND
    pixels: the same ink at the same place. (v2 confirmed on ANY pixel within r_px; with letter-sized units that let
    luck confirm about a fifth of them in the self-test, the checker 17:08 fix 2.)
    finder_found: bool per unit (index 0 = unit 1). confirmer_found_mask: bool image of the confirmer's FOUND units."""
    near = ndi.binary_dilation(np.asarray(confirmer_found_mask, bool), structure=EIGHT, iterations=int(r_px)) \
        if r_px > 0 else np.asarray(confirmer_found_mask, bool)
    n = len(finder_found)
    if n == 0:
        return np.zeros(0, bool)
    frac = ndi.mean(near.astype(np.float32), finder_lab, np.arange(1, n + 1))
    return np.asarray(finder_found, bool) & (np.asarray(frac) >= min_frac)


def _relocate(units_lab, n_units, eligible, rng, tries=50):
    """every unit of a label image moved, whole, to a random place where all its pixels land on eligible papyrus"""
    out = np.zeros(units_lab.shape, bool)
    H, W = units_lab.shape
    dropped = 0
    for i, sl in enumerate(ndi.find_objects(units_lab), start=1):
        if sl is None:
            continue
        m = units_lab[sl] == i
        hh, ww = m.shape
        for _ in range(tries):
            z, u = int(rng.integers(0, H - hh + 1)), int(rng.integers(0, W - ww + 1))
            if eligible[z:z + hh, u:u + ww][m].all():
                out[z:z + hh, u:u + ww] |= m
                break
        else:
            dropped += 1
    return out, dropped


def chance_allows(real, relocated, shifted, max_chance_share=0.2):
    """A9(e), the one decision rule (letter_rule and loop both call this): labels may be added only if the real count
    of confirmations exceeds EVERY relocated count AND EVERY along-sheet shifted count, and the relocated mean is at
    most max_chance_share of the real count (the checker 17:08 fix 2; 17:23: the shifts decide too)."""
    relocated, shifted = list(relocated), list(shifted)
    return bool(real > 0 and relocated and shifted and real > max(relocated) and real > max(shifted)
                and float(np.mean(relocated)) <= max_chance_share * real)


def chance_confirmation(finder_lab, finder_found, confirmer_found_mask, eligible_mask, h_px, r_px=4,
                        draws=20, seed=9101, steps=tuple(range(2, 12)), max_chance_share=0.2):
    """A9(e): how many confirmations would luck or line structure give?
    relocated: the confirmer's FOUND units, each moved whole to a random eligible place of the read area (draws times).
    shifted:   the confirmer's map shifted along the sheet (axis 1) by +-k*h for k in steps, kept on eligible papyrus.
    The decision is chance_allows(real, relocated, shifted)."""
    cm = np.asarray(confirmer_found_mask, bool)
    el = np.asarray(eligible_mask, bool)
    real = int(confirmed(finder_lab, finder_found, cm, r_px).sum())
    clab, cn = ndi.label(cm, structure=EIGHT)
    rng = np.random.default_rng(seed)
    relocated, dropped = [], []
    for _ in range(draws):
        mk, dr = _relocate(clab, cn, el, rng)
        relocated.append(int(confirmed(finder_lab, finder_found, mk, r_px).sum()))
        dropped.append(dr)
    shifted = []
    for k in steps:
        for sgn in (1, -1):
            sm = np.roll(cm, sgn * int(round(k * h_px)), axis=1) & el
            shifted.append(int(confirmed(finder_lab, finder_found, sm, r_px).sum()))
    return {'real': real, 'relocated': relocated, 'shifted': shifted,
            'relocated_mean': float(np.mean(relocated)), 'relocated_max': int(max(relocated)),
            'shifted_mean': float(np.mean(shifted)), 'shifted_max': int(max(shifted)),
            'units_dropped_per_draw': float(np.mean(dropped)), 'chance_share': (float(np.mean(relocated)) / real) if real else None,
            'labels_allowed': chance_allows(real, relocated, shifted, max_chance_share)}


def far_from_labels(lab, n_units, labels, dist_px):
    """bool per unit (index 0 = unit 1): every pixel of the unit lies at least dist_px from every label pixel"""
    if n_units == 0:
        return np.zeros(0, bool)
    d = ndi.distance_transform_edt(~np.asarray(labels, bool))
    return np.asarray(ndi.minimum(d, lab, np.arange(1, n_units + 1))) >= dist_px


def text_vs_margin(far_found_per_place, far_area_cm2_per_place, null_found_per_place, null_area_cm2_per_place, **kw):
    """C4, the checker 17:23 (the dry test only, by the hidden labels, after the round's decisions are logged): FOUND units
    lying at least 2m from every label, per cm2 of read papyrus at least 2m from every label, against null half B, by
    A8's permutation test. A word 'TEXT PAPYRUS ABOVE THE NULL' means A8's exchangeability is not supported here
    (or the labels miss ink); 'NO DIFFERENCE SHOWN' otherwise."""
    r = excess(far_found_per_place, far_area_cm2_per_place, null_found_per_place, null_area_cm2_per_place, **kw)
    if r is None:
        return None
    r = dict(r)
    r['word_text_vs_margin'] = 'TEXT PAPYRUS ABOVE THE NULL' if r['word'] == 'EXCESS' else 'NO DIFFERENCE SHOWN'
    return r


def letters(conf_mask, h_px, w_px, min_line=3, box_h=(0.5, 1.5), box_w=(0.3, 2.0), gap_h=3.0, band_h=0.5):
    """A10, 'letter-sized ink on a line, by rule' (reports only; never a label by itself).
    Groups = CONFIRMED pixels joined within one stroke width; a group is letter-sized if its box is box_h * h tall and
    box_w * h wide. It is ON A LINE if at least min_line - 1 OTHER letter-sized groups have z-centroids within
    band_h * h of ITS OWN z-centroid and lie within gap_h * h of it along the sheet (box to box). No chaining
    (the checker 17:08 fix 6: v2 chained groups, so a third could sit far from the first one's line)."""
    m = np.asarray(conf_mask, bool)
    if not m.any():
        return []
    joined = ndi.binary_dilation(m, structure=EIGHT, iterations=max(1, int(round(w_px / 2.0))))
    lab, n = ndi.label(joined, structure=EIGHT)
    lab = np.where(m, lab, 0)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        zz, uu = np.nonzero(lab[sl] == i)
        if zz.size == 0:
            continue
        hz = zz.max() - zz.min() + 1
        wu = uu.max() - uu.min() + 1
        if box_h[0] * h_px <= hz <= box_h[1] * h_px and box_w[0] * h_px <= wu <= box_w[1] * h_px:
            out.append({'zc': float(zz.mean() + sl[0].start), 'u0': int(uu.min() + sl[1].start),
                        'u1': int(uu.max() + sl[1].start), 'h': int(hz), 'w': int(wu)})
    res = []
    for i, d in enumerate(out):
        near = 0
        for j, e in enumerate(out):
            if i == j:
                continue
            gap = max(e['u0'] - d['u1'], d['u0'] - e['u1'], 0)
            if abs(e['zc'] - d['zc']) <= band_h * h_px and gap <= gap_h * h_px:
                near += 1
        d = dict(d)
        d['on_line_with'] = near
        d['letter_sized_on_line'] = near >= min_line - 1
        res.append(d)
    return res
