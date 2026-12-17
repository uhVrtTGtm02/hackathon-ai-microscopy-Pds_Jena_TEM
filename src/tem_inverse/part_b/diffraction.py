from pathlib import Path
import csv, io, zipfile, datetime, os
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from functools import lru_cache
TEMPLATES = {}  # (material, camera length in mm) -> 256 x 256 float array, filled by templates.load
FIELDS=["specimen","a_A"]
EXPORTS={"PartB_predictions.csv":FIELDS,"PartB_transfer.csv":["aligned_material","median_a"]}
# 1. Build the angular graph and match candidate reflection families.
"""Radial/angular graph matching and opposite spot detection."""
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates, gaussian_filter1d
from scipy.signal import find_peaks, peak_widths
from scipy.optimize import least_squares
N = 720
G_MIN = .10
DG = .002
MAX_NODES = 14
MIN_PROM = .035   # fraction of maximum discovery statistic, not a p-value
MAX_REL_SHIFT = .035   # allow +/- 3.5% around each prior lattice parameter
BEAM = 96          # maximum retained hypotheses per node
STO_ROTATION = 36.87  # assumed second domain, degrees. Set None for a single domain
LAG = np.arange(N)*360./N
LAG_MASK = (LAG>=12)&(LAG<=168)
# Only selected characteristic families in these specific TEM-view projections.
# Each value is (nominal lattice A, [(hkl, relative weight), ...]).
REF = {
    'au': (4.078, [('111',1),('200',.85),('220',1),('311',.7),
                   ('222',.6),('400',.45),('331',.25),('420',.25)]),
    'si': (5.431, [('111',1),('220',1),('311',.9),('400',.55),
                   ('331',.6),('422',.45),('333',.25),('440',.25)]),
    'sto': (3.905, [('110',1),('200',1),('100',.1),('210',.2),
                    ('220',.25),('300',.1),('310',.2),('400',.2)])
}
COL = {'au':'#d78300','si':'#3267bc','sto':'#078577'}

def norm_hkl(h):
    return np.linalg.norm([int(i) for i in h])

def center(im):
    y,x = np.indices(im.shape)
    cx,cy = (np.array(im.shape[::-1])-1)/2
    w = im * (np.hypot(x-cx,y-cy)<=6)
    if w.sum() <= 0:
        raise ValueError('Central beam missing')
    return np.array([(w*x).sum(),(w*y).sum()])/w.sum()
def angles(m,hkl):
    target=sorted(map(int,hkl))
    phi=[]
    for h in range(-4,5):
        for l in range(-4,5):
            if m=='sto':
                if sorted([abs(h),abs(l),0])==target:
                    u=np.degrees(np.arctan2(l,h))
                    phi.append(u)
                    if STO_ROTATION is not None: phi.append(u+STO_ROTATION)
            elif sorted([abs(h),abs(h),abs(l)])==target:
                phi.append(np.degrees(np.arctan2(l,np.sqrt(2)*h)))
    return np.array(phi)%360

def template(m,hkl,k,r):
    a=angles(m,hkl)
    spikes=np.zeros(N)
    np.add.at(spikes,np.rint(a*N/360).astype(int)%N,1)
    width=np.clip(np.degrees(1.6*k/r),1.2,6)
    return gaussian_filter1d(spikes,width*N/360,mode='wrap')

def unit(x):
    x=x-x.mean()
    return x/max(np.linalg.norm(x),1e-12)


# %% Factorised tensor. F has axes [radius, Fourier order].
def covariance(F,i,j):
    """Integer i,j or broadcastable arrays. Last axis is shift, 0 to 359.5 deg."""
    return np.fft.irfft(F[i].conj()*F[j],n=N,axis=-1)/(N-1)

def tensor(x):
    # Input: rows of angular profiles. Output: full covariance and Pearson cubes.
    y=x-x.mean(1,keepdims=True)
    F=np.fft.rfft(y,axis=1)
    ids=np.arange(len(y))
    C=covariance(F,ids[:,None],ids[None,:])
    sd=np.sqrt(np.maximum(C[ids,ids,0],0))
    return C,C/np.maximum(sd[:,None,None]*sd[None,:,None],1e-14)

def discover(im,k,c):
    x,y=c
    g=np.arange(G_MIN,min(x,y,im.shape[1]-1-x,im.shape[0]-1-y)*k,DG)
    if len(g)<10: raise ValueError('Insufficient radial coverage')
    t=np.deg2rad(LAG)
    raw=map_coordinates(im,[y+g[:,None]/k*np.sin(t),x+g[:,None]/k*np.cos(t)],order=1)
    X=np.log1p(raw); X-=X.mean(1,keepdims=True)
    F=np.fft.rfft(X,axis=1)
    var=(X*X).sum(1)/(N-1)
    opp=(X*np.roll(X,N//2,axis=1)).sum(1)/(N-1)
    # Opposite reflections reinforce one another. Keep a variance component
    # for weak or unequal pairs. No material labels or templates used here.
    signal=gaussian_filter1d(.8*np.maximum(opp,0)+.2*var,max(.75,.35*k/DG))
    ids,props=find_peaks(signal,distance=max(2,round(1.7*k/DG)),
                         prominence=max(1e-10,MIN_PROM*signal.max()))
    widths=peak_widths(signal,ids)[0]*DG if len(ids) else []
    nodes=[]; profiles=[]
    for ix in sorted(np.argsort(-props['prominences'])[:MAX_NODES]):
        j=ids[ix]; prominence=props['prominences'][ix]
        # Refine the radius using the local radial energy of paired peaks.
        # Subtract each circle's median before measuring the positive excess.
        half=np.clip(.75*widths[ix],max(.006,1.1*k),max(.023,2*k))
        if len(ids)>1: half=min(half,.45*DG*min(abs(ids[ids!=j]-j)))
        band=np.flatnonzero(abs(g-g[j])<=max(half,1.01*DG))
        P=raw[band]; E=np.maximum(P-np.median(P,axis=1,keepdims=True),0)
        mass=np.sqrt(E*np.roll(E,N//2,axis=1)).sum(1)
        mass=np.maximum(mass-np.min(mass),0)
        r=float(mass@g[band]/mass.sum()) if mass.sum()>0 else g[j]
        w=np.exp(-.5*((g-r)/max(.0025,.65*k))**2);w/=w.sum()
        profile=np.einsum('i,ij->j',w,X)
        profiles.append(profile)
        nodes.append(dict(id=len(nodes),g=r,bin_g=g[j],width=widths[ix],prominence=prominence,
                     intensity=raw[j].mean(),variance=var[j],opposite_cov=opp[j],
                     strength=np.sqrt(prominence/max(signal.max(),1e-12)),
                     edge_truncated=bool(g[-1]-g[j]<half)))
    C,R=tensor(np.array(profiles).reshape(-1,N))
    return g,F,var,opp,signal,nodes,C,R

def curve_features(R):
    # Fold the signs of angular lag to be insensitive to mirror orientation.
    A=.5*(R[...,LAG_MASK]+R[...,(-np.flatnonzero(LAG_MASK))%N])
    A=A-A.mean(-1,keepdims=True)
    return A/np.maximum(np.linalg.norm(A,axis=-1,keepdims=True),1e-12)

# %% Explicit graph objective. Match one measured node to at most one family,
# preserving increasing radius. Partial matches allow missing and spurious nodes.
def reference(m,k,limit):
    a,fam=REF[m]
    # Au/Si zone [1,-1,0], STO [001]. Exclude families absent from the model.
    refs=sorted([(norm_hkl(h),h,w) for h,w in fam
                 if G_MIN<=norm_hkl(h)/a<=limit and len(angles(m,h))])
    if not refs: return [],np.empty((0,0,N))
    T=np.array([template(m,h,k,q/a) for q,h,w in refs])
    return refs,tensor(T)[1]

def fit_a(nodes,refs,pairs,k):
    if not pairs:return np.nan
    roots=np.array([refs[j][0] for i,j in pairs])
    g=np.array([nodes[i]['g'] for i,j in pairs])
    w=np.sqrt([nodes[i]['strength'] for i,j in pairs])
    return float(least_squares(lambda a:w*(roots/a[0]-g),[np.median(roots/g)],
                loss='soft_l1',f_scale=max(.0015,.25*k),bounds=(2,8)).x[0])

def match(nodes,R,m,k,limit):
    a0=REF[m][0]; refs,T=reference(m,k,limit)
    n=len(nodes); b=len(refs)
    # Similarity of entire curves computed only for compatible assignments.
    O=curve_features(R); H=curve_features(T)
    denom=sum(x['strength'] for x in nodes) or 1.
    total=sum(x[2] for x in refs) or 1.
    eligible=[]
    for i,x in enumerate(nodes):
        eligible.append([j for j,(root,h,w) in enumerate(refs)
                         if abs(root/x['g']/a0-1)<=MAX_REL_SHIFT])
    memo={}
    def similarity(i,j,u,v):
        key=(i,j,u,v)
        if key not in memo:
            memo[key]=float(np.clip(O[i,u]@H[j,v],-1,1))
        return memo[key]
    def objective(pairs,mode):
        if not pairs:return (0.,0.,np.nan,np.nan)
        root=np.array([refs[j][0] for i,j in pairs])
        q=np.array([nodes[i]['g'] for i,j in pairs])
        weight=np.array([.62*nodes[i]['strength']/denom+.38*refs[j][2]/total for i,j in pairs])
        inv_a=np.sum(root*q*weight)/np.sum(root**2*weight)
        sigma=max(.003,.55*k)
        # Loose reference prior and internal common-lattice consistency.
        quality=np.exp(-.5*((root*inv_a-q)/sigma)**2-.5*((1/inv_a/a0-1)/.024)**2)
        wt=quality*weight
        radial=wt.sum()
        if mode=='radial':return (radial,radial,np.nan,np.nan)
        auto=sum(w*max(0.,similarity(i,j,i,j)) for (i,j),w in zip(pairs,wt))/max(radial,1e-12)
        cross=mass=0.
        for s,(i,j) in enumerate(pairs):
            for t,(u,v) in enumerate(pairs[:s]):
                if abs(q[s]-q[t])<max(.012,2*k): continue
                z=np.sqrt(wt[s]*wt[t])
                cross+=z*max(0.,similarity(i,j,u,v));mass+=z
        cross=cross/mass if mass>1e-12 else np.nan
        score=radial*(.65+.35*auto)
        if mode=='graph' and np.isfinite(cross):score=radial*(.50+.20*auto+.30*cross)
        return score,radial,auto,cross
    results=[]
    for mode in ('radial','auto','graph'):
        states=[()]
        for i,options in enumerate(eligible):
            if not options:continue
            nxt=states+[p+((i,j),) for p in states for j in options if not p or j>p[-1][1]]
            states=sorted(nxt,key=lambda p:objective(p,mode)[0],reverse=True)[:BEAM]
        pairs=states[0]
        score,radial,auto,cross=objective(pairs,mode)
        est=fit_a(nodes,refs,pairs,k)
        loo=max((abs(fit_a(nodes,refs,pairs[:i]+pairs[i+1:],k)-est)
                 for i in range(len(pairs))),default=np.nan) if len(pairs)>1 else np.nan
        results.append(dict(method=mode,material=m,score=score,radial=radial,auto_sim=auto,
              cross_sim=cross,a_A=est,n_match=len(pairs),loo_A=loo,
              assignment=' '.join(f"{i}:{refs[j][1]}" for i,j in pairs),
              pairs=pairs,refs=refs,T=T))
    return results

def summarise(results,nodes):
    winners=[]
    for mode in ('radial','auto','graph'):
        ranked=sorted([z for z in results if z['method']==mode],key=lambda z:-z['score'])
        z=ranked[0]; gap=z['score']-ranked[1]['score']
        ok=gap>1e-8 and z['score']>.04
        flags=[]
        if not ok: flags.append('unresolved')
        if gap<.10: flags.append('small margin')
        if z['n_match']<2: flags.append('single or no family')
        if z['loo_A']>.005: flags.append('sensitive to family removal')
        if any(nodes[i]['edge_truncated'] for i,j in z['pairs']): flags.append('edge truncation')
        if mode=='graph' and not np.isfinite(z['cross_sim']):flags.append('no usable cross edge')
        winners.append(dict(method=mode,specimen=z['material'] if ok else '',
             a_A=z['a_A'] if ok else np.nan,margin=gap,review=' / '.join(flags),
             **{a['material']:a['score'] for a in ranked},
             **{key:z[key] for key in ['n_match','loo_A','assignment','auto_sim','cross_sim']}))
    return winners
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter, maximum_filter
G = [0.10]
MAX_SPOTS=48
Z_MIN=5.
def refine(im,x,y):
    # Fit the linear intensity with an elliptical Gaussian and sloping background.
    patch = im[y-4:y+5,x-4:x+5]
    patch = patch / max(patch.max(),1e-12)
    v,u = np.mgrid[-4:5,-4:5]
    b = np.median(patch)
    def residual(t):
        dx,dy,sx,sy,amp,b0,bx,by = t
        return (b0+bx*u+by*v+amp*np.exp(-.5*(((u-dx)/sx)**2+
                    ((v-dy)/sy)**2))-patch).ravel()
    fit = least_squares(residual,[0,0,1.4,1.4,max(.02,1-b),b,0,0],
          bounds=([-2,-2,.45,.45,0,-1,-1,-1],[2,2,4,4,3,2,1,1]),
          loss='soft_l1', f_scale=.08, max_nfev=70)
    dx,dy,sx,sy,amp = fit.x[:5]
    err = np.sqrt(np.mean(fit.fun**2))/max(amp,1e-8)
    ok = fit.success and max(abs(dx),abs(dy))<1.98 and err<.45
    return (x+dx if ok else x, y+dy if ok else y, float(err),ok)

def detect(im,c,k):
    y,x = np.indices(im.shape)
    r = np.hypot(x-c[0],y-c[1])
    # Square-root scaling reduces dominance of the central beam and shot noise.
    a = np.sqrt(im)
    blur = np.clip(.009/k,.85,2.4)
    d = gaussian_filter(a,blur)-gaussian_filter(a,4*blur)
    valid = (r*k>=G[0]) & (x>=4)&(y>=4)&(x<im.shape[1]-4)&(y<im.shape[0]-4)
    noise = np.median(abs(d[valid]-np.median(d[valid])))*1.4826
    floor = max(noise*.45,np.percentile(abs(d[valid]),99.9)*.018,1e-12)
    z = np.zeros_like(d)
    rings = (r//8).astype(int)
    for i in np.unique(rings[valid]):
        m = valid & (rings==i)
        v = d[m]; med = np.median(v)
        z[m] = (v-med)/max(floor,1.4826*np.median(abs(v-med)))
    yy,xx = np.where(valid & (d==maximum_filter(d,9)) & (z>=Z_MIN) & (d>0))
    rows = []
    for j in np.argsort(-d[yy,xx])[:MAX_SPOTS]:
        X,Y,err,ok = refine(im,xx[j],yy[j])
        rows.append([X,Y,z[yy[j],xx[j]],d[yy[j],xx[j]],err,ok])
    df = pd.DataFrame(rows,columns=['x','y','contrast_z','response','fit_error','fit_ok'])
    pts = df[['x','y']].to_numpy(float)
    if len(pts):
        dist = cdist(pts,2*c-pts)
        near = dist.argmin(axis=1)
        ids = np.arange(len(pts))
        paired = (near[near]==ids)&(dist[ids,near]<3.0)&(near!=ids)
        df['opposite_id'] = np.where(paired,near,-1)
        df['paired'] = paired
        # Half the separation cancels first-order beam-centre errors.
        radii = np.linalg.norm(pts-c,axis=1)
        radii[paired] = .5*np.linalg.norm((pts-pts[near])[paired],axis=1)
        df['g_invA'] = radii*k
        df['angle_deg'] = np.degrees(np.arctan2(pts[:,1]-c[1],pts[:,0]-c[0]))%360
        df['d_A'] = 1/df.g_invA
    else:
        for name in ['opposite_id','paired','g_invA','angle_deg','d_A']:
            df[name] = []
    return df,d

# 2. Template alignment and independent opposite-spot check.
from scipy.optimize import minimize_scalar
MATS=list(REF)
A0={m:REF[m][0] for m in MATS}
CAM=[600,800,1000,1500,2000]
K=dict(zip(CAM,[.01142205,.00856654,.00685323,.00456882,.00342661]))
Y,X=np.indices((256,256),dtype=float)-127.5
R=np.hypot(X,Y)
def norm(x):
    return x/max(np.linalg.norm(x),1e-14)
@lru_cache(60)
def tmpl(m,cam,field=0):
    return TEMPLATES[m,cam]
def feature(im,cam):
    # Beam plus first halo removed. All detector directions including corners.
    idx=R*K[cam]>.22
    a=np.sqrt(np.maximum(im[idx],0))
    return norm(a-a.mean())
def centered(im,c):
    return map_coordinates(im,[Y+c[1],X+c[0]],order=1,mode='constant')
def ps(im,k):
    # Polar transform followed by angular whitening. Circular shift = rotation.
    g=np.arange(.20,127*k,k)
    t=np.arange(360)*np.pi/180.
    z=map_coordinates(np.sqrt(im),[127.5+g[:,None]/k*np.sin(t),127.5+g[:,None]/k*np.cos(t)],order=1)
    z-=z.mean(1,keepdims=True)
    return np.fft.rfft(norm(z),axis=1)
def scale_fit(obs,cam,mat,angle=0):
    # Fit reciprocal image dilation, sampling only energetic locations plus a regular grid.
    # g_obs/g_ref = a_ref/a_obs. To predict an observation at pixel r, sample r*a_obs/a_ref.
    ref=np.sqrt(tmpl(mat,cam))
    good=(R*K[cam]>.21)&(R<122)
    idx=good&((np.indices(R.shape)[0]%4==0)&(np.indices(R.shape)[1]%4==0) |
              (obs>np.percentile(obs[good],94)))
    u=np.sqrt(obs[idx]);u=norm(u-u.mean())
    t=np.deg2rad(angle)
    x=X[idx]*np.cos(t)+Y[idx]*np.sin(t);y=-X[idx]*np.sin(t)+Y[idx]*np.cos(t)
    def loss(s):
        z=map_coordinates(ref,[127.5+s*y,127.5+s*x],order=1)
        return -u@norm(z-z.mean())
    fit=minimize_scalar(loss,bounds=(.967,1.033),method='bounded',options={'xatol':1.e-6})
    return A0[mat]*fit.x,-fit.fun
def spot_index(df,k):
    # One measurement per opposite peak pair. All corners can contribute.
    take=df[(df.opposite_id>df.index)&(df.g_invA>.20)]
    g=take.g_invA.to_numpy()
    scores={}; fits={};counts={}
    for m in MATS:
        roots=np.array([norm_hkl(h) for h,_ in REF[m][1]])
        aa=np.linspace(.97,1.03,121)*A0[m]
        if not len(g):
            scores[m]=0;fits[m]=np.nan;counts[m]=0;continue
        w=take.response.to_numpy()**.5*np.where(take.fit_ok,1,.25)
        diff=abs(g[None,:,None]-roots[None,None,:]/aa[:,None,None])
        sigma=max(.003,k*.45)
        kernel=np.exp(-.5*(diff.min(2)/sigma)**2)
        sc=(kernel@w)/w.sum()*np.exp(-.5*((aa/A0[m]-1)/.022)**2)
        j=sc.argmax();scores[m]=sc[j]
        obs=roots[diff[j].argmin(1)]/g
        keep=kernel[j]>.1
        counts[m]=len(set(roots[diff[j].argmin(1)][keep]))
        if keep.any():
            r=obs[keep];wt=w[keep]
            fit=np.median(r)
            for _ in range(5):fit=np.average(r,weights=wt/np.hypot(.008,r-fit))
            fits[m]=fit
        else:fits[m]=np.nan
    m=max(scores,key=scores.get)
    return m,fits[m],counts[m],scores

# 3. Produce both the challenge estimate and the rotation-aware estimate.
def analyse(im,row):
    cam=int(row["camera_length_mm"])
    k=float(row["k_per_px_invA"])
    if cam not in K or abs(k-K[cam])>1e-7: raise ValueError("Unexpected calibration")
    c=center(im)
    g,_,_,_,_,nodes,_,Q=discover(im,k,c)
    cand=[x for m in MATS for x in match(nodes,Q,m,k,g[-1])]
    graph=summarise(cand,nodes)[-1]
    gm,ga=graph["specimen"],graph["a_A"]
    obs=np.maximum(centered(im,c),0)
    f=feature(obs,cam)
    z=ps(obs,K[cam])
    sims,rot,angle={},{},{}
    for m in MATS:
        ref=tmpl(m,cam)
        sims[m]=f@feature(ref,cam)
        corr=np.fft.irfft(np.sum(z*np.conj(ps(ref,K[cam])),axis=0),n=360)
        rot[m]=corr.max()
        angle[m]=int(corr.argmax())
    m=max(sims,key=sims.get)
    rm=max(rot,key=rot.get)
    fixed=scale_fit(obs,cam,m)[0]*K[cam]/k
    rotated=scale_fit(obs,cam,rm,angle[rm])[0]*K[cam]/k
    spots,_=detect(im,c,k)
    sm,sa,nfam,_=spot_index(spots,k)
    mat=gm or sm
    geom=ga if gm and np.isfinite(ga) else (sa if mat==sm else np.nan)
    if mat==sm and np.isfinite(sa) and np.isfinite(geom) and nfam>=2 and abs(sa-geom)<.012:
        geom=np.median([geom,sa])
    gap=sims[m]-sorted(sims.values())[-2]
    gate=sims[m]>.78 and gap>.09 and abs(fixed-A0[m])<.025
    label,value=(m,fixed) if gate else (mat,geom)
    vals=[rotated]+[x for lab,x in [(gm,ga),(sm,sa)] if lab==rm and np.isfinite(x)]
    median=float(np.median(vals))
    review=bool(graph["review"] or not gate or len({label,rm,gm,sm})>1 or np.ptp(vals)>=.02)
    return dict(specimen=label,a_A=value,method="fixed_scale" if gate else "geometry",
                aligned_material=rm,median_a=median,rotation_deg=angle[rm],rotated_a=rotated,
                camera_mm=cam,calibration=k,template_corr=sims[m],margin=gap,
                graph_material=gm,graph_a=ga,spot_material=sm,spot_a=sa,
                families=graph["n_match"],assignment=graph["assignment"],
                graph_note=graph["review"],review=review)
