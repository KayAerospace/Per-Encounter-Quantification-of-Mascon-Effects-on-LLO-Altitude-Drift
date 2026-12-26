"""mascon_core.py : shared code for the revised notebooks (NB05v3, NB08v3, NB10v3).
Same spherical-harmonic evaluator as NB01 (GRGM900C), plus the corrected Gauss map (with the r*e term and the semilatus-rectum increment)."""
"""Shared core: GRGM900C SH evaluator (same math as NB01/NB10), frames, Keplerian helpers."""
import math, numpy as np
from pathlib import Path
from dataclasses import dataclass
from numba import njit

@dataclass
class SHModel:
    C: np.ndarray; S: np.ndarray; Lmax: int; mu: float; Rref: float

def load_sh(path="gravity_models/gggrx_0900c_sha.tab", Lcap=200):
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    parts = [p.strip() for p in lines[0].split(",") if p.strip()]
    Rref, mu, Lmax = float(parts[0]), float(parts[1]), int(float(parts[3]))
    L = min(Lcap, Lmax)
    C = np.zeros((L+1, L+1)); S = np.zeros((L+1, L+1))
    for ln in lines[2:]:
        if len(ln) < 107: continue
        try: l = int(ln[0:5]); m = int(ln[6:11])
        except ValueError: continue
        if l > L: continue
        C[l, m] = float(ln[12:35]); S[l, m] = float(ln[36:59])
    if C[0, 0] == 0.0: C[0, 0] = 1.0
    return SHModel(C, S, L, mu, Rref)

@njit(cache=True)
def _alf(sp, cp, L):
    P = np.zeros((L+1, L+1)); dP = np.zeros((L+1, L+1)); P[0, 0] = 1.0
    for m in range(1, L+1):
        f = math.sqrt((2.*m+1.)/(2.*m))
        P[m, m] = cp*f*P[m-1, m-1]; dP[m, m] = f*(-sp*P[m-1, m-1] + cp*dP[m-1, m-1])
    for m in range(0, L):
        f = math.sqrt(2.*m+3.)
        P[m+1, m] = sp*f*P[m, m]; dP[m+1, m] = f*(cp*P[m, m] + sp*dP[m, m])
    for m in range(0, L+1):
        for l in range(m+2, L+1):
            ls = float(l); ms = float(m)
            a = math.sqrt((4.*ls*ls-1.)/(ls*ls-ms*ms)); b = math.sqrt(((ls-1.)**2-ms*ms)/(4.*(ls-1.)**2-1.))
            P[l, m] = a*(sp*P[l-1, m] - b*P[l-2, m])
            dP[l, m] = a*(cp*P[l-1, m] + sp*dP[l-1, m] - b*dP[l-2, m])
    return P, dP

@njit(cache=True)
def _grav(C, S, L, mu, aref, x, y, z):
    r = math.sqrt(x*x+y*y+z*z); lam = math.atan2(y, x); sp = z/r
    cp = math.sqrt(max(0., 1.-sp*sp))
    if cp < 1e-10:
        sp = math.copysign(math.sqrt(1.-1e-20), sp); cp = 1e-10
    P, dP = _alf(sp, cp, L)
    cosml = np.empty(L+1); sinml = np.empty(L+1); cosml[0] = 1.; sinml[0] = 0.
    c1 = math.cos(lam); s1 = math.sin(lam)
    for m in range(1, L+1):
        cosml[m] = cosml[m-1]*c1 - sinml[m-1]*s1; sinml[m] = sinml[m-1]*c1 + cosml[m-1]*s1
    rho = aref/r; ar = 0.; ap = 0.; al = 0.; rl = 1.
    for l in range(0, L+1):
        if l > 0: rl *= rho
        sV = 0.; sd = 0.; sl = 0.
        for m in range(0, l+1):
            t = C[l, m]*cosml[m] + S[l, m]*sinml[m]
            sV += P[l, m]*t; sd += dP[l, m]*t
            if m > 0: sl += P[l, m]*m*(-C[l, m]*sinml[m] + S[l, m]*cosml[m])
        ar += (l+1)*rl*sV; ap += rl*sd; al += rl*sl
    r2 = r*r
    ar_o = -(mu/r2)*ar; ap_o = -(mu/r2)*ap; al_o = -(mu/r2)*(al/cp)
    cl = math.cos(lam); sln = math.sin(lam)
    return (ar_o*cp*cl + ap_o*(-sp)*cl + al_o*(-sln),
            ar_o*cp*sln + ap_o*(-sp)*sln + al_o*cl,
            ar_o*sp + ap_o*cp)

def g_fixed(sh, rf):
    return np.array(_grav(sh.C, sh.S, sh.Lmax, sh.mu, sh.Rref, float(rf[0]), float(rf[1]), float(rf[2])))

OMEGA = 2.6616995e-6
def R3(th):
    c, s = math.cos(th), math.sin(th); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def g_inertial(sh, r, t):
    th = OMEGA*t; Rm = R3(-th)
    return R3(th) @ g_fixed(sh, Rm @ r)

from scipy.integrate import cumulative_trapezoid as ct

def kepler_time(nu, e, n):
    E = 2*np.arctan2(math.sqrt(1-e)*np.sin(nu/2), math.sqrt(1+e)*np.cos(nu/2))
    Mn = E - e*np.sin(E)
    return Mn/n

def map_orbit(sh, r, v, t_abs0, M=4001, basis=None, gate=None):
    """First-order Gauss map over one revolution of the Keplerian reference defined by (r,v) at t_abs0.
    Returns dict with full-orbit increments and cumulative arrays. Includes the r*e term."""
    mu = sh.mu
    h = np.cross(r, v); hn = np.linalg.norm(h); nh = h/hn; p = hn**2/mu
    ev = np.cross(v, h)/mu - r/np.linalg.norm(r); e = np.linalg.norm(ev)
    if basis is not None: ph, qh = basis                       # fixed user basis (e.g. NB05 style)
    else:
        ph = ev/e if e > 1e-9 else r/np.linalg.norm(r)
        qh = np.cross(nh, ph)
    # if basis is not periapsis-aligned the e-vector orientation is carried by e_p,e_q; for e~0 irrelevant
    nu_s = math.atan2(r@qh, r@ph)
    nu = nu_s + np.linspace(0, 2*math.pi, M)
    # reference eccentricity direction: periapsis along ph only if basis is None; otherwise use cos(nu - w)
    if basis is None: w = 0.0
    else: w = math.atan2(ev@qh, ev@ph) if e > 1e-9 else 0.0
    rr = p/(1+e*np.cos(nu-w))
    pos = rr[:, None]*(np.cos(nu)[:, None]*ph + np.sin(nu)[:, None]*qh)
    a = p/(1-e*e); n = math.sqrt(mu/a**3)
    tt = kepler_time(nu-w, e, n)
    tt = tt - tt[0]; tt = np.where(tt < 0, tt + 2*math.pi/n, tt)  # monotone unwrap across periapsis
    tt = np.maximum.accumulate(tt)
    rhat = pos/rr[:, None]; that = np.cross(nh, rhat)
    g = np.array([g_inertial(sh, pos[j], t_abs0+tt[j]) for j in range(M)])
    dg = g + mu*pos/rr[:, None]**3
    AR = np.einsum('ij,ij->i', dg, rhat); AT = np.einsum('ij,ij->i', dg, that); AN = dg@nh
    c = rr**2/hn**2
    # NOTE general-e Gauss (basis aligned with periapsis, nu-w measured from periapsis)
    nuw = nu - w
    de_p_int = c*(p*np.sin(nuw)*AR + ((p+rr)*np.cos(nuw) + rr*e)*AT)
    de_q_int = c*(-p*np.cos(nuw)*AR + (p+rr)*np.sin(nuw)*AT)
    dp_int = 2*rr**3/mu*AT
    cum = lambda f: ct(f, nu, initial=0)
    out = dict(nu=nu, t=tt, AR=AR, AT=AT, AN=AN, rr=rr, p=p, e=e, ph=ph, qh=qh, w=w, nh=nh,
               dep=cum(de_p_int), deq=cum(de_q_int), dpc=cum(dp_int),
               de_p_int=de_p_int, de_q_int=de_q_int, dp_int=dp_int, dgmag=np.linalg.norm(dg, axis=1))
    out['de_full'] = np.array([out['dep'][-1], out['deq'][-1]]); out['dp_full'] = out['dpc'][-1]
    out['de3'] = out['de_full'][0]*ph + out['de_full'][1]*qh
    # first-order radial response along the orbit
    ecosr = e*np.cos(nuw)
    out['dr'] = out['dpc']/(1+ecosr) - p*(out['dep']*np.cos(nuw)+out['deq']*np.sin(nuw))/(1+ecosr)**2
    return out



# ---------------------------------------------------------------------------
# Truth propagation helpers (used by NB10)
# ---------------------------------------------------------------------------
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def make_rhs(sh):
    def rhs(t, y):
        th = OMEGA*t; c, s = math.cos(th), math.sin(th)
        xf, yf = c*y[0] + s*y[1], -s*y[0] + c*y[1]
        gx, gy, gz = _grav(sh.C, sh.S, sh.Lmax, sh.mu, sh.Rref, xf, yf, y[2])
        return np.array([y[3], y[4], y[5], c*gx - s*gy, s*gx + c*gy, gz])
    return rhs

def osculating(y, mu):
    r, v = y[:3], y[3:]; h = np.cross(r, v)
    e = np.cross(v, h)/mu - r/np.linalg.norm(r)
    return e, (h@h)/mu, h

def orbit_boundaries(sol, n_orbits, T_guess):
    """Revolution k ends when the truth position returns to the direction it had at the start of revolution k."""
    tb = [0.0]
    for _ in range(n_orbits):
        y = sol.sol(tb[-1]); r = y[:3]; h = np.cross(r, y[3:]); nh = h/np.linalg.norm(h)
        ps = r/np.linalg.norm(r); qs = np.cross(nh, ps)
        f = lambda t: math.atan2(sol.sol(t)[:3]@qs, sol.sol(t)[:3]@ps)
        tb.append(brentq(f, tb[-1]+0.95*T_guess, tb[-1]+1.05*T_guess, xtol=1e-6))
    return np.array(tb)
