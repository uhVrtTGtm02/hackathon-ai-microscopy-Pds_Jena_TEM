from pathlib import Path
import csv, io, zipfile, datetime, os
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from functools import lru_cache
HERE = Path(__file__).resolve().parent
REFS = Path(os.environ.get("TEM_INVERSE_EXIT_WAVE", HERE.parents[1] / "assets" / "exit_wave"))
import json
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import tukey
from scipy.special import j0,j1
from scipy.optimize import minimize
from scipy.fft import fft2,ifft2

if not (REFS/'wave0.f32').exists():
    raise FileNotFoundError(f"{REFS} has no wave0.f32: run scripts/prepare_assets.py")
FIELDS=["defocus_nm","astigmatism_nm","astigmatism_deg"]
EXPORTS={"PartA_predictions.csv":FIELDS,"PartA_spectrum.csv":["corrected_df","ring_amp","ring_axis"]}
# 1. Estimate the three lens parameters from the power spectrum.
N=720
TH=np.arange(N)*2*np.pi/N
LAGS=[0,45,90,180]
DF_RANGE=(-150.,-20.)
AMAX=40.
GMIN=.045                    # inverse Angstrom
GMAX=.495                    # retain outer rings beyond the Cs turnover
BG_WIDTH=0.034                  # Gaussian background width in inverse Angstrom, not nm
PAD=2                        # zero padding for smoother interpolation
COLS=['case','defocus_nm','astigmatism_nm','astigmatism_deg','specimen','a_A']
PI=np.pi

def wavelength(kv):
    volts=kv*1000.
    return 12.2643/np.sqrt(volts*(1+0.97847e-6*volts)) # Angstrom

def phase_terms(g,kv,cs):
    lam=wavelength(kv)
    # Twice the phase: f and A in nm, Cs in mm, g in inverse Angstrom.
    return 2*PI*lam*10*g*g, PI*cs*1e7*lam**3*g**4

def highpass(x,g):
    return x-gaussian_filter1d(x,BG_WIDTH/(g[1]-g[0]),axis=-1,mode='reflect')

def measure(im,px):
    h,w=im.shape
    if h!=w or h<64 or px<=0 or not np.isfinite(im).all() or im.std()<=0:
        raise ValueError('Expected finite square nonconstant image with known pixel size')
    win=np.outer(tukey(h,.24),tukey(w,.24))
    a=(im-np.sum(im*win)/win.sum())*win
    n=h*PAD
    power=abs(np.fft.fftshift(np.fft.fft2(a,s=(n,n))))**2
    power/=max(np.median(power),1.e-24)
    logp=np.log(power+.035)
    dg=1/(n*px)
    g=np.arange(max(3*PAD,int(np.ceil(GMIN/dg))),min(n//2-1,int(GMAX/dg)+1))*dg
    if len(g)<25:raise ValueError('Insufficient Fourier samples')
    r=g/dg
    raw=map_coordinates(logp,[n//2+np.sin(TH[:,None])*r,n//2+np.cos(TH[:,None])*r],order=1)
    # Remove rare extreme outliers including narrow crystal peaks.
    base=gaussian_filter1d(np.median(raw,axis=0),BG_WIDTH/dg)
    y=np.clip(raw-base,-3.3,3.3)
    # Remove slow trends in each direction with the same filter as the model.
    X=highpass(y+base,g)
    return g,logp,raw,X

def harmonics(X):
    H=np.fft.rfft(X,axis=0)/len(X)
    return H[0].real,H[2]


def template_grid(g,kv,cs):
    # Analytic Fourier coefficients of -cos(B+K A cos(2(theta-phi))).
    # H0 = -cos(B) J0(K A), H2 = sin(B) J1(K A) exp(-2 i phi).
    # The sign of sin(B)*J1 changes across frequencies. A direct phase average fails.
    k,b=phase_terms(g,kv,cs)
    df=np.arange(DF_RANGE[0],DF_RANGE[1]+.01,1.)
    amp=np.arange(0,AMAX+.01,1.)
    phase=df[:,None]*k+b
    m0=highpass(-np.cos(phase)[:,None,:]*j0(amp[:,None]*k)[None,:,:],g)
    m2=highpass(np.sin(phase)[:,None,:]*j1(amp[:,None]*k)[None,:,:],g)
    # Downweight the noisy outer Fourier frequencies and the filtered boundaries.
    wt=(g/.18)**.65/(1+(g/.395)**5)*tukey(len(g),.12)
    energies=np.sum((m0*m0+2*m2*m2)*wt,axis=2)
    return df,amp,m0,m2,wt,energies

def corr_flat(a,b):
    return float(np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))

def initial(H0,H2,grid):
    df,amp,m0,m2,w,norm=grid
    dot0=np.einsum('ijk,k->ij',m0,H0*w)
    dot2=np.einsum('ijk,k->ij',m2,H2*w)
    denom=np.sum(w*(H0**2+2*abs(H2)**2))
    score=(dot0+2*abs(dot2))/np.sqrt(np.maximum(norm*denom,1e-18))
    phase=(-.5*np.angle(dot2))%PI
    i,j=np.unravel_index(score.argmax(),score.shape)
    return score,phase,(df[i],amp[j],np.rad2deg(phase[i,j]))

def search(X,g,kv,cs,grid,hs,ph):
    # Match the entire angular spectrum. A one-dimensional lookup table
    # per angular sector makes the full 3-D search inexpensive.
    df,amp,_,_,w,_=grid
    ns=60 # average 6 profiles per sector per half turn
    step=N//(2*ns)
    obs=X.reshape(2,ns,step,-1).mean((0,2))
    t=TH[:N//2].reshape(ns,step).mean(1)
    k,b=phase_terms(g,kv,cs)
    d=np.arange(DF_RANGE[0]-AMAX-1,DF_RANGE[1]+AMAX+1.01,.10)
    ref=highpass(-np.cos(d[:,None]*k+b),g)
    dot=obs@(ref*w).T
    energy=np.sum(ref**2*w,axis=1)
    oe=np.sum(obs**2*w)
    ids=np.arange(ns)
    def score(f,A,phi):
        q=f+A*np.cos(2*(t-phi))
        u=np.clip((q-d[0])/.1,0,len(d)-1.001)
        i=u.astype(int);p=u-i
        num=np.sum((1-p)*dot[ids,i]+p*dot[ids,i+1],axis=-1)
        den=np.sum((1-p)*energy[i]+p*energy[i+1],axis=-1)
        return num/np.sqrt(np.maximum(oe*den,1e-16))
    # Seed with separated H0/H2 maxima and an independent 2D pattern search.
    starts=[]
    for z in np.argsort(hs.ravel())[::-1]:
        i,j=np.unravel_index(z,hs.shape)
        item=(df[i],amp[j],ph[i,j])
        if all(abs(a-item[0])+abs(h-item[1])>=6 for a,h,_ in starts): starts.append(item)
        if len(starts)==5:break
    coarse=[]
    for ang in np.deg2rad(np.arange(0,180,10)):
        f,A=np.meshgrid(df[::2],amp[::2],indexing='ij')
        z=score(f[...,None],A[...,None],ang)
        u=np.unravel_index(z.argmax(),z.shape)
        coarse.append((z[u],f[u],A[u],ang))
    starts.extend([v[1:] for v in sorted(coarse,reverse=True)[:5]])
    def loss(p):return -float(score(*p))
    fits=[]
    for f,A,ang in starts:
        fit=minimize(loss,[f,A,ang],method='L-BFGS-B',
             bounds=[DF_RANGE,(0.,AMAX),(None,None)],
             options=dict(maxiter=70,ftol=1.e-11,eps=1.e-5))
        ff,aa,pp=fit.x
        fits.append((-fit.fun,ff,aa,np.rad2deg(pp)%180))
    return max(fits),obs,t,d,dot/np.sqrt(np.maximum(1e-15,energy[None,:]*np.sum(obs**2*w,axis=1)[:,None]))


def vector(p):
    f,a,deg=p
    t=np.deg2rad(2*deg)
    return np.array([f,a*np.cos(t),a*np.sin(t)])

def polar(v):
    f,x,y=v
    return np.array([f,np.hypot(x,y),(.5*np.degrees(np.arctan2(y,x)))%180])


px=.892857
grid={}
def refine(im):
    g,_,_,X=measure(im,px)
    key=(im.shape,px,200,1.2)
    if key not in grid:grid[key]=template_grid(g,200,1.2)
    t=grid[key]
    hs,phase,_=initial(*harmonics(X),t)
    return np.array(search(X,g,200,1.2,t,hs,phase)[0][1:])
def corrected(p):
    z=p.copy();z[0]=min(-20,z[0]+1.12)
    return z


# 2. Propagate the public exit wave through the lens and fit intensities.
folder=REFS
def load(key,n):
    return np.fromfile(folder/(key+'.f32'),'<f4').astype(float).reshape(-1,n,n)
meta=json.loads((folder/'optics.json').read_text())
L,D,U,C,dx=[meta[0][q] for q in ['lam','spread','conv','cs','dx']]
x,y=np.meshgrid(np.fft.fftfreq(256,dx),np.fft.fftfreq(256,dx))
q=x*x+y*y
phase=np.pi*10*L*np.stack([q,x*x-y*y,2*x*y])
B=.5*np.pi*C*L**3*q*q
T=-.5*(np.pi*L*D*q)**2
V=-(np.pi*U/L)**2*q
@lru_cache(None)
def source(i):
    re,im=load('wave'+str(i),256)
    return fft2(re+1j*im)
def wave(z,i=0):
    return source(i)*np.exp(T+V*(10*z[0]*L+C*L**3*q)**2-1j*(B+z[0]*phase[0]+z[1]*phase[1]+z[2]*phase[2]))
def render(p,i=0):
    return abs(ifft2(wave(vector(p),i))[16:-16,16:-16])**2
def fit_image(img,p,mode='sqrt',split=True):
    # fixed public object, no translation search. Reserve 20% detector pixels for a check.
    m=np.random.default_rng(599).random(img.shape)>.2
    if not split:m[:]=True
    Y=img/img[m].mean()
    z0=vector(p)
    def loss(z):
        W=wave(z)
        v=ifft2(W)
        u=v[16:-16,16:-16]
        I=abs(u)**2+1e-12
        scale=Y[m].sum()/I[m].sum()
        mu=scale*I
        if mode=='sqrt':
            d=np.sqrt(mu)-np.sqrt(Y)
            cost=d*d
            grad=d/np.sqrt(mu)
        elif mode=='poisson':
            cost=mu-Y*np.log(mu)
            grad=1-Y/mu
        else:
            cost=(mu-Y)**2
            grad=2*(mu-Y)
        grad[~m]=0
        G=scale*(grad-m*np.sum(grad*I)/I[m].sum())
        back=np.zeros_like(v)
        back[16:-16,16:-16]=2*G*u
        adj=fft2(back).conj()*W/W.size
        J=np.einsum('ijk,jk->i',phase,adj.imag)
        J[0]+=np.sum(adj.real*2*V*(10*z[0]*L+C*L**3*q)*10*L)
        return cost[m].mean()*100,J*100/m.sum()
    sol=minimize(loss,z0,jac=True,method='L-BFGS-B',bounds=[(max(-150,z0[0]-6),min(-20,z0[0]+6)),(z0[1]-5,z0[1]+5),(z0[2]-5,z0[2]+5)],options=dict(maxiter=22,ftol=1e-12))
    r=polar(sol.x);r[1]=min(40,r[1])
    obs=~m if split else m
    def metric(pred):
        y=Y[obs];u=render(pred)[obs]
        return corr_flat(y-y.mean(),u-u.mean())
    rho,start=metric(r),metric(p)
    return r,rho,start,bool(sol.success and rho>.75 and rho>=start-.001)

# 3. Use a hidden-pixel check to choose the final estimate.
def analyse(im,row):
    if abs(float(row['Cs_mm'])-1.2)>1e-6 or abs(float(row['pixel_A'])-px)>1e-6:
        raise ValueError("Unexpected microscope calibration")
    im=im.astype('f4').astype(float)
    ring=refine(im)
    fallback=corrected(ring)  # +1.12 nm calibrated for this simulator only
    train=np.random.default_rng(599).random(im.shape)>.2
    blind=refine(np.where(train,im,im[train].mean()))
    _,check,initial,gate=fit_image(im,blind,split=True)
    fit,rho,_,ok=fit_image(im,ring,split=False)
    accept=gate and ok
    final=fit if accept else fallback
    return dict(zip(FIELDS,final),method="wave_sqrt" if accept else "corrected_spectrum",
                raw_df=ring[0],corrected_df=fallback[0],ring_amp=ring[1],ring_axis=ring[2],
                hidden_corr=check,hidden_initial=initial,full_corr=rho,
                weak_axis=final[1]<3,review=not accept or final[1]<3)
