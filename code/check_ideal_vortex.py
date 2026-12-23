#!/usr/bin/env python3
"""Check the ideal charge-2 vortex throughput curve independently of qagpm_throughput.py.

Computes the curve for four Lyot stops, compares the adopted one with the measured values of
UT 2026 Dec 19, and evaluates the "exposure plus one frame period" rule at the cold-test settings.

Usage
-----
    python3 check_ideal_vortex.py

Writes ``ideal_vortex_check.csv`` (one row per stop) in the current folder, replacing any there.
"""
import numpy as np, csv
def curve(offs, co=0.11, so=0.95, si=0.15, d=256, n=2048):
    """Compute the ideal charge-2 vortex throughput within 1 lambda/D, relative to 7 lambda/D.

    Parameters
    ----------
    offs : ndarray
        Star offsets, lambda/D.
    co, so, si : float
        Central obscuration, and Lyot stop outer and inner diameters, in pupil diameters.
    d, n : int
        Pupil diameter and grid size, px.

    Returns
    -------
    T : ndarray
        Aperture flux at each offset over that at 7 lambda/D.
    """
    v = np.arange(n) - n/2 + 0.5            # half-pixel centered: vortex between pixels
    x, y = np.meshgrid(v, v); rho = np.hypot(x, y)/(d/2); s = n/d
    P = ((rho<=1)&(rho>=co)).astype(complex); L = (rho<=so)&(rho>=si)
    ph = np.exp(2j*np.arctan2(y, x)); a = np.exp(-1j*np.pi*(np.arange(n))/n)
    # DFT sampled at half-integer focal pixels
    m = np.exp(2j*np.pi*0.5*np.arange(n)*(-1)/n)
    M = np.outer(m, m); sg = np.where((np.arange(n)[:,None]+np.arange(n))%2, -1, 1)
    F = lambda e: np.fft.fftshift(np.fft.fft2(e*M))
    Fi = lambda E: np.fft.ifft2(np.fft.ifftshift(E))/M
    # input grid origin shift: pure focal phase, applied so the vortex acts on the true field
    f = np.arange(n)-n/2+0.5; c = np.exp(-2j*np.pi*f*(-n/2+0.5)/n); C = np.outer(c, c)
    out = []
    for r in list(offs)+[7.0]:
        E = F(P*np.exp(2j*np.pi*x*r/d))*C
        g = Fi(E*ph/C)*L
        I = np.abs(F(g))**2
        out.append(I[np.hypot(x-r*s, y) < s].sum())
    out = np.array(out); return out[:-1]/out[-1]
offs = np.array([0.0,.5,.7,.8,.9,1,1.1,1.2,1.56,1.87,2.0,2.22,3.22,3.64])
rows=[]
for name,k in dict(adopted=dict(), matched=dict(so=1.0,si=0.11), tighter=dict(so=0.90,si=0.20), wide_hole=dict(so=0.95,si=0.30)).items():
    T=curve(offs,**k); r50=np.interp(.5,T[:8],offs[:8]); rows.append([name,round(r50,3)]+T.round(3).tolist())
    print(name,'r50=%.3f'%r50,dict(zip(offs,T.round(3))))
g=curve(offs,d=128,n=1024); print('half grid', g.round(3))
meas={3.64:.93,3.22:.92,2.22:.85,2.0:.81,1.87:.75,1.56:.74}
A=dict(zip(offs,curve(offs)))
q=np.array([meas[k]/A[k] for k in meas]); print('measured/ideal',q.round(3),'mean %.3f sd %.3f'%(q.mean(),q.std(ddof=1)))
print('cold test, exposure + one frame period: 9.86/4.99 ratio', (9.86+10)/(4.99+10),'measured 1.32; vs 9.98 ms:',(4.99+10)/9.98,(9.86+10)/9.98)
print('1 ms at 7 ms period ->',1+7,'ms; 4.99 ms at 7 ms ->',4.99+7)
with open('ideal_vortex_check.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['stop','r50_lamD']+[f'T_{o}' for o in offs]); w.writerows(rows)
