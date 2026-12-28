"""Compare nod times in low gain with the same background processing for every nod time.

Usage: python3 lowgain_fair_nods.py BINNED WANDER_PREFIX REGIONS OUT_CSV [test]

With "test", the images are replaced by one fixed image plus white noise at the measured
level. Every result should then be close to sqrt((settled + lost) / settled).

BINNED is the output of lowgain_bin.py, WANDER_PREFIX that of
lowgain_wander.py and REGIONS the mask of gnomic_region_mask.py ("-" for none). The noise is that of a point source's fitted
amplitude (least squares with the PSF as template), for a single-aperture PSF (Gaussian,
FWHM 27 px) and for a Fizeau PSF (the same envelope with fringes 14.8 px apart). Bins
within 150 px of a star position, near the field stops or in the warm patch are left out;
without REGIONS, only those within 60 px of the slanted edge of a stop. The noise is divided by the pixel noise of an ideal exposure of equal clock time
with no lost time and no filter, so that all numbers compare as sensitivity (1 is
perfect). After a high pass, the template is the high-passed PSF.

A second table, OUT_CSV with "_pairs" before its ending, has the value of each pair of the real nods.
Shorter settled times cut from long nods keep the long nods' spacing between the two A-B pairs, so they
miss part of what faster nods gain; compare "short" at 60 s with "nods" at 136 s for real nod cycles.

Tests:
  stare : files 328 to 526 cut into a whole A-B-A sequence, for 40 and 120 s lost per nod
  nods  : real nods of 2 minutes or longer, 40 s lost; the difference of two A-B pairs around
          neighboring nod moves of the same direction, which cancels any fixed A-B pattern and a
          linear drift. Shorter settled times use the ends of the same nods next to the moves.
  short : the same for real nods of 1 to 2 minutes

Processings (the same for every nod time):
  offset  : one offset per beam
  scale   : scaling factor and offset per beam
  scale_q : scaling factor and offset per beam and quadrant
  modesK  : scale_q and K background modes, fitted at least outside the 300 px square
            that is tested, so that they cannot remove a source there
  +rows   : and minus the mean of each detector row in its beam and quadrant, also taken
            only outside the tested square
Each is also run with a high pass: minus a Gaussian-smoothed copy, FWHM high_pass_px.
All of this is done with every good pixel (mask "none") and without the pixels that
wander (mask "wander"), where the stare uses the mask found in the nods and the nods use
the one found in the stare.

Notes
-----
From the GNOMIC-Commissioning project. Changed: the beams may be at different nod positions,
long and short nods are kept apart, and only neighboring moves of the same direction are compared.
"""
import csv
import multiprocessing as mp
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

STARS = ((464, 405), (466, 946), (1009, 436), (1012, 981))
F, FWHM, FRINGE = 4, 27.0, 14.8
WIDTHS = (40, 81)
G = {}


def rms(d):
    """Return the rms about the median after 5-sigma clipping, in the units of d."""
    d = d - np.median(d)
    s = np.percentile(np.abs(d), 68.27)
    for _ in range(20):
        s = d[np.abs(d) < 5 * s].std()
    return s


class Field:
    """The usable bins and the filters on them.

    Parameters
    ----------
    ok : ndarray of bool, shape (n, n)
        Usable bins.
    w : ndarray, shape (n, n), optional
        Weight of each bin. None gives every bin the same weight.
    """

    def __init__(self, ok, w=None):
        self.n = ok.shape[0]
        w = np.where(ok, 1.0 if w is None else w, 0.0)
        self.ok, self.w, ok = ok, w, w
        self.m = 2 * self.n
        k = np.fft.fftfreq(self.m)
        self.gauss, self.norm = {}, {}
        for h in WIDTHS:
            g = np.exp(-2 * (np.pi * (h / F / 2.3548) * k)**2)
            self.gauss[h] = (g[:, None] * g[None])[:, :self.n + 1]
            self.norm[h] = self.conv(ok, self.gauss[h])
        r = np.fft.fftfreq(self.m, 1 / self.m) * F
        e = np.exp(-4 * np.log(2) * (r[:, None]**2 + r[None]**2) / FWHM**2)
        self.psf = {"single": e, "fizeau": e * (1 + np.cos(2 * np.pi * r[None] / FRINGE)) / 2}
        self.ft = {k: np.fft.rfft2(v) for k, v in self.psf.items()}
        self.ft2 = {k: np.fft.rfft2(v**2) for k, v in self.psf.items()}
        self.den = {k: self.conv(ok, v) for k, v in self.ft2.items()}
        for q in ("single", "fizeau"):                         # the source as the high pass leaves it
            for h in WIDTHS:
                g = np.exp(-2 * (np.pi * (h / F / 2.3548) * k)**2)
                s = np.fft.irfft2(self.ft[q] * (1 - g[:, None] * g[None][:, :self.n + 1]), (self.m, self.m))
                self.ft[q, h] = np.fft.rfft2(s)
                self.den[q, h] = self.conv(ok, np.fft.rfft2(s**2))
        self.cover = {k: self.den[k] / (self.psf[k]**2).sum() for k in self.psf}

    def conv(self, a, ft):
        """Convolve an (n, n) image with a kernel given by its transform."""
        return np.fft.irfft2(np.fft.rfft2(a, (self.m, self.m)) * ft, (self.m, self.m))[:self.n, :self.n]

    def high(self, d, h):
        """Subtract the Gaussian-smoothed image, FWHM h px, from image d."""
        return np.where(self.ok, d - self.conv(self.w * np.where(self.ok, d, 0), self.gauss[h]) / np.maximum(self.norm[h], 1e-9), 0)

    def amp(self, d, psf, h=0):
        """Return the fitted amplitude of a source at every bin of an image high-passed at h px (0: not)."""
        k = (psf, h) if h else psf
        return self.conv(self.w * np.where(self.ok, d, 0), self.ft[k]) / np.maximum(self.den[k], 1e-9)

    def noise(self, sigma, psf):
        """Return the amplitude noise for independent noise sigma per bin."""
        return np.sqrt(np.maximum(self.conv(np.where(self.ok, sigma, 0)**2, self.ft2[psf]), 0)) / np.maximum(self.den[psf], 1e-9)


def lsq(A, y, use):
    """Return the residual y - A c for all rows, with c from a clipped fit to the rows in use."""
    g = use.copy()
    for _ in range(4):
        c = np.linalg.lstsq(A[g], y[g], rcond=None)[0]
        e = y - A @ c
        g = use & (np.abs(e) < 4 * rms(e[use]))
    return e


def rowfix(v, use, rows):
    """Return v minus the clipped mean of its detector row, taken from the bins in use.

    Parameters
    ----------
    v : ndarray, shape (nbin,)
        Residual at every bin.
    use : ndarray of bool, shape (nbin,)
        Bins that may enter the means.
    rows : ndarray of int, shape (nbin,)
        Index of the row, counted separately in each beam and quadrant.
    """
    n, g = rows.max() + 1, use.copy()
    for _ in range(4):
        c = np.bincount(rows, g, n)
        m = np.bincount(rows, np.where(g, v, 0), n) / np.maximum(c, 1)
        e = v - m[rows]
        g = use & (np.abs(e) < 3.5 * rms(e[use]))
    return v - np.where(c >= 12, m, 0)[rows]


def setup(path, prefix, regions="-"):
    """Fill G with the fields, the images, the regions and their pixel noise.

    Parameters
    ----------
    path, prefix : str
        The binned images and the start of the names of the wander-masked ones ("-" to
        run without them).
    regions : str, default "-"
        The mask of the field stops and the warm patch, or "-" for none.
    """
    z = np.load(path)
    num, t, lock, img, dif = (z[k] for k in ("num", "t", "lock", "img", "dif"))
    sx = np.char.add(z["sx"].astype(str), z["dx"].astype(str))    # position of both beams
    n = img.shape[1]
    y, x = np.mgrid[:n, :n] * F + 2
    ok = np.isfinite(img).all(0)
    lev = np.median(img[:, ok], axis=0)
    ok[ok] = (lev > 5000) & (lev < 11000)
    for a, b in STARS:
        ok &= np.hypot(x - a, y - b) > 150
    edge = 607.6 + 0.1556 * x                                  # slanted edge of the upper beam's stop
    ok &= (x < 1290) & (x > 130) & (np.abs(y - edge) > 60)
    if regions != "-":
        m = np.load(regions)["sub"][:n * F, :n * F]
        ok &= m.reshape(n, F, n, F).max((1, 3)) == 0
    sig = np.full((n, n), np.nan)
    sig[ok] = dif[:, ok].std(0)
    ok &= np.nan_to_num(sig, nan=1e9) < 1.6 * np.nanmedian(sig)
    fld = Field(ok)
    sig = np.where(ok, np.array([fld.high(np.where(ok, d, 0), WIDTHS[0]) for d in dif[::4]]).std(0), 0)
    top = y > edge
    quad = np.where(y >= 859, np.where(x >= 724, 1, 5), np.where(x >= 724, 2, 6))
    where = {"Lower Beam": ~top, "Upper Beam": top}
    region = {(p, q): ok & (fld.cover[q] > 0.8) & w for p, w in where.items() for q in fld.psf}
    full = Field(np.ones((n, n), bool))
    c = n // 2
    keep = {(0, q): 1.0 for q in fld.psf}
    for q in fld.psf:
        s = np.roll(full.psf[q], (c, c), (0, 1))[:n, :n]
        for h in WIDTHS:
            keep[h, q] = full.amp(full.high(s, h), q, h)[c, c]
    sets = {"none": (ok, fld, img[:, ok].astype(np.float64))}
    for name in ("stare", "nods") if prefix != "-" else ():
        w = np.load("%s_%s.npz" % (prefix, name))
        assert (w["num"] == num).all()
        o = ok & np.isfinite(w["img"]).all(0)
        sets[name] = (o, Field(o, w["cnt"] / z["cnt"][ok].mean()), w["img"][:, o].astype(np.float64))
    rows = y + 10000 * quad + 100000 * top
    G.update(sets=sets, quad=quad + 10 * top, top=top, rows=rows, n=n, num=num, t=t, lock=lock, sx=sx, region=region, keep=keep,
             ideal={k: np.sqrt(np.mean(fld.noise(sig, k[1])[m]**2)) for k, m in region.items()}, sig=sig, cnt=z["cnt"],
             fold=2 * ((x // 300) % 2) + ((y - 694) // 300) % 2)


def choose(mask):
    """Make the images of one mask ("none", "stare" or "nods") the current ones."""
    ok, fld, I = G["sets"][mask]
    G.update(ok=ok, fld=fld, I=I, tk=G["top"][ok], group=G["quad"][ok], row=np.unique(G["rows"][ok], return_inverse=True)[1])


def process(a, b, wins):
    """Yield (name, high-pass width, amplitude map by PSF) for the difference a - b.

    Parameters
    ----------
    a, b : ndarray, shape (nbin,)
        Mean images of the two positions.
    wins : list of ndarray of int
        Files of each window. Their changes within a window, which hold no steady
        source, give the background modes.
    """
    fld, ok, n, I, tk, gk, fold, row = (G[k] for k in ("fld", "ok", "n", "I", "tk", "group", "fold", "row"))
    fk, d, base = fold[ok], a - b, {}
    base["offset"] = np.where(tk, d - np.median(d[tk]), d - np.median(d[~tk]))
    for name, grp in (("scale", tk.astype(int)), ("scale_q", gk)):
        e = np.zeros(len(d))
        for g in np.unique(grp):
            i = grp == g
            e[i] = lsq(np.c_[np.ones(i.sum()), b[i] / 8000 - 1], d[i], np.ones(i.sum(), bool))
        base[name] = e
    for name, v in base.items():
        u = np.zeros((n, n))
        u[ok] = v
        for h in (0,) + WIDTHS:
            w = fld.high(u, h) if h else u
            yield name, h, {q: fld.amp(w, q, h) for q in fld.psf}
    R = np.concatenate([I[w] - I[w].mean(0) for w in wins])
    for q in np.unique(gk):
        R[:, gk == q] -= R[:, gk == q].mean(1)[:, None]
    for K in (4, 12):
        res = np.zeros((4, len(d)))
        for g in (tk, ~tk):
            Rg = R[:, g]
            vec = np.linalg.eigh(Rg @ Rg.T)[1]
            M = vec[:, ::-1][:, :K].T @ Rg
            cols = [(M / M.std(1)[:, None]).T]
            for q in np.unique(gk[g]):
                i = (gk[g] == q).astype(float)
                cols += [i[:, None], (i * (b[g] / 8000 - 1))[:, None]]
            A = np.concatenate(cols, 1)
            for k in range(4):
                res[k, g] = lsq(A, d[g], fk[g] != k)
        both = {"modes%d" % K: res}
        if K == 12:
            both["modes12+rows"] = np.array([rowfix(res[k], fk != k, row) for k in range(4)])
        for name, v in both.items():
            for h in (0,) + WIDTHS:
                maps = {q: np.zeros((n, n)) for q in fld.psf}
                for k in range(4):
                    u = np.zeros((n, n))
                    u[ok] = v[k]
                    w = fld.high(u, h) if h else u
                    for q in fld.psf:
                        maps[q] = np.where(fold == k, fld.amp(w, q, h), maps[q])
                yield name, h, maps


def stare(job):
    """Return the table rows of the stare test for (settled time, time lost, mask)."""
    T, lost, mask = job
    choose(mask)
    t, num, I, region, keep, ideal = (G[k] for k in ("t", "num", "I", "region", "keep", "ideal"))
    st = np.flatnonzero((num >= 328) & (num <= 526))
    ts = t[st] - t[st[0]]
    step = T + lost
    k = int((ts[-1] + 4 + lost) // step)
    k -= (k + 1) % 2
    if k < 3:
        return []
    res = {}
    for s0 in np.linspace(0, ts[-1] + 4 - (k * step - lost), 5):
        wins = [st[(ts >= s0 + i * step - 1) & (ts < s0 + i * step + T - 1)] for i in range(k)]
        w = np.array([0.5 if i in (0, k - 1) else 1.0 for i in range(k)])
        a = sum(w[i] * I[wins[i]].mean(0) for i in range(0, k, 2)) / w[::2].sum()
        b = sum(w[i] * I[wins[i]].mean(0) for i in range(1, k, 2)) / w[1::2].sum()
        m = np.array([len(v) for v in wins])
        white = np.sqrt((w[::2]**2 / m[::2]).sum() / w[::2].sum()**2 + (w[1::2]**2 / m[1::2]).sum() / w[1::2].sum()**2)
        for name, h, maps in process(a, b, wins):
            for (p, q), r in region.items():
                res.setdefault((name, h, q, p), []).append(rms(maps[q][r]) / keep[h, q] / (ideal[p, q] * white) * np.sqrt(step / T))
    return [("stare", "none" if mask == "none" else "wander", lost, T, k) + key + (np.mean(v), np.std(v)) for key, v in res.items()]


def nods():
    """Return the real nods as lists of file indices."""
    num, lock, sx = G["num"], G["lock"], G["sx"]
    ev, cur = [], []
    for i in np.flatnonzero(num > 526):
        if lock[i] and (not cur or (sx[i] == sx[cur[-1]] and num[i] - num[cur[-1]] == 1)):
            cur.append(i)
        else:
            ev += [cur] if len(cur) >= 15 else []
            cur = [i] if lock[i] else []
    return ev + ([cur] if len(cur) >= 15 else [])


def real(job):
    """Test the real nods.

    Parameters
    ----------
    job : tuple of (str, int, str)
        Kind of nods ("nods" or "short"), settled time in seconds and mask.

    Returns
    -------
    rows : list of tuple
        Rows of the table.
    pairs : list of tuple
        For each A-B pair difference: kind, mask, settled time, first file, time between the middles of its two A-B pairs in
        seconds, processing, high pass, PSF, beam and noise over ideal.
    """
    kind, T, mask = job
    choose(mask)
    I, region, keep, ideal = (G[k] for k in ("I", "region", "keep", "ideal"))
    ev, m, res, first = nods(), T // 4, {}, []
    num, t, sx = G["num"], G["t"], G["sx"]
    near = [t[b[0]] - t[a[-1]] < 80 and sx[a[0]] != sx[b[0]] for a, b in zip(ev, ev[1:])]
    long_ = [len(e) >= 30 for e in ev]
    for i in range(len(ev) - 1):
        for j in (i + 2,):
            if j + 1 >= len(ev) or not (near[i] and near[i + 1] and near[j]) or sx[ev[i][0]] != sx[ev[j][0]]:
                continue
            if any(long_[q] != (kind == "nods") for q in (i, i + 1, j, j + 1)):
                continue
            wins = [np.array(ev[i][-m:]), np.array(ev[i + 1][:m]), np.array(ev[j][-m:]), np.array(ev[j + 1][:m])]
            if min(len(w) for w in wins) < m:
                continue
            first.append((int(num[wins[0][0]]), float(t[wins[2]].mean() + t[wins[3]].mean() - t[wins[0]].mean() - t[wins[1]].mean()) / 2))
            M = [I[w].mean(0) for w in wins]
            for (name, h, u), (_, _, v) in zip(process(M[0], M[1], wins), process(M[2], M[3], wins)):
                for (p, q), r in region.items():
                    res.setdefault((name, h, q, p), []).append(rms((u[q] - v[q])[r] / 2) / keep[h, q] / (ideal[p, q] / np.sqrt(m)) * np.sqrt((T + 40) / T))
    label = "none" if mask == "none" else "wander"
    return ([(kind, label, 40, T, len(v)) + key + (np.mean(v), np.std(v)) for key, v in res.items()],
            [(kind, label, T, f, round(dt)) + key + (round(float(x), 4),) for key, v in res.items() for (f, dt), x in zip(first, v)])


def main(path, prefix, regions, out, test=False):
    """Run all tests in parallel and write the table.

    Parameters
    ----------
    path, prefix, regions, out : str
        Binned images, start of the names of the wander-masked ones, mask of the regions and
        the CSV file to write.
    test : bool, default False
        Whether to use synthetic white noise.
    """
    setup(path, prefix, regions)
    if test:
        rng = np.random.default_rng(1)
        for k, (o, f, I) in G["sets"].items():
            G["sets"][k] = o, f, I.mean(0) + rng.normal(size=I.shape) * (G["sig"] * np.sqrt(G["cnt"]) / np.sqrt(f.w * G["cnt"][G["sets"]["none"][0]].mean() if k != "none" else G["cnt"]))[o]
    choose("none")
    print("usable bins:", G["ok"].sum(), "| tested:", {k: int(m.sum()) for k, m in G["region"].items()})
    print("amplitude recovered after the high pass (should be 1):", {k: round(float(v), 3) for k, v in G["keep"].items() if k[0]})
    print("pixel noise of one file on a source [ADU]:", {k: round(float(v), 4) for k, v in G["ideal"].items()})
    print("real nods:", [(str(G["sx"][e[0]]), int(G["num"][e[0]]), int(G["num"][e[-1]]), 4 * len(e)) for e in nods()], flush=True)
    with mp.get_context("fork").Pool(4) as pool:
        a = pool.map_async(stare, [(T, L, m) for m in ("none", "nods") if m in G["sets"] for L in (40, 120) for T in (180, 140, 90, 60, 44)] if (G["num"] == 400).any() else [], 1)
        b = pool.map_async(real, [(k, T, m) for m in ("none", "stare") if m in G["sets"] for k, T in (("nods", 136), ("nods", 88), ("nods", 60), ("nods", 44), ("short", 60), ("short", 44))], 1)
        a, b = a.get(), b.get()
    rows = [r for part in a + [q[0] for q in b] for r in part]
    with open(os.path.splitext(out)[0] + "_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("test", "mask", "settled_s", "first_file", "pair_spacing_s", "processing", "high_pass_px", "psf", "region", "noise_over_ideal"))
        w.writerows(r for q in b for r in q[1])
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("test", "mask", "lost_s", "settled_s", "windows_or_pairs", "processing", "high_pass_px", "psf", "region", "noise_over_ideal", "scatter"))
        w.writerows([r[:9] + ("%.4f" % r[9], "%.4f" % r[10]) for r in rows])
    print("saved", len(rows), "rows")


if __name__ == "__main__":
    main(*sys.argv[1:5], sys.argv[5:] == ["test"])
