#!/usr/bin/env python3
"""Point-in-time backtests on six past seasons, 2020-21 to 2025-26.

  python3 fpl_backtest.py accuracy       projection error by season
  python3 fpl_backtest.py transfers 30   captain rules, transfer rules and the threshold test

Needs numpy and pandas; downloads github.com/vaastav/Fantasy-Premier-League once.
Every gameweek g is predicted only from rows of gameweeks before g.

What these files cannot prove was known before a deadline is NOT used:
  - ownership and transfers: no capture time is recorded, so they are excluded;
  - fixture lists: only the final list exists, so future opponents, blanks and doubles are
    ignored (every team is assumed to play once a week). The live model does use fixtures,
    and that part is tested only on this season's dated snapshots (fpl_model.py);
  - injury news and FPL's own projections: not recorded, so not used.
Price and club features use gameweek g-1. A transfer is paid at the price of gameweek g,
which a manager sees when he buys. DERIVED data: 2020-21 to 2022-23 use goals and assists
because xG is missing or partial.
"""
import json, pathlib, subprocess, sys
from collections import defaultdict
from multiprocessing import Pool
import numpy as np, pandas as pd
REPO='https://github.com/vaastav/Fantasy-Premier-League'
CACHE_DIR=pathlib.Path('.backtest');CACHE_DIR.mkdir(exist_ok=True)
def fetch(s,f):
    """git instead of raw downloads, which get rate-limited"""
    p=CACHE_DIR/f"{s}-{f.replace('/','_')}"
    if not p.exists():
        r=CACHE_DIR/'source'
        if not r.exists():subprocess.run(['git','clone','-q','--depth','1','--filter=blob:none','--no-checkout',REPO,str(r)],check=True)
        x=subprocess.run(['git','-C',str(r),'show',f'HEAD:data/{s}/{f}'],capture_output=True,check=True).stdout
        if len(x)<100:raise RuntimeError(f'empty file {s}/{f}')
        p.write_bytes(x)
    return p
POS={'GK':1,'GKP':1,'DEF':2,'MID':3,'FWD':4}
class BaseData:
    def __init__(z,s):
        d=season(s);z.s=s;z.N=int(d.GW.max());ids=sorted(d.element.unique());ix={e:i for i,e in enumerate(ids)};n=len(ids);d['i']=d.element.map(ix);G=z.N+1
        z.name=d.groupby('i').name.last().to_dict()
        f=lambda c:np.nan_to_num(d.pivot_table(index='i',columns='GW',values=c,aggfunc='sum').reindex(index=range(n),columns=range(G)).values)
        z.P,z.M,z.X,z.ST=f('total_points'),f('minutes'),f('expected_goal_involvements'),f('starts')
        z.val=d.pivot_table(index='i',columns='GW',values='value',aggfunc='first').reindex(index=range(n),columns=range(G)).ffill(axis=1).values
        z.pos=d.groupby('i').pos.last().reindex(range(n)).values.astype(int)
        z.team=d.pivot_table(index='i',columns='GW',values='tid',aggfunc='last').reindex(index=range(n),columns=range(G)).ffill(axis=1).bfill(axis=1).values
        z.listed=d.pivot_table(index='i',columns='GW',values='fixture',aggfunc='count').reindex(index=range(n),columns=range(G)).notna().values
        z.known=np.zeros_like(z.listed)
        for g in range(2,G):z.known[:,g]=z.listed[:,max(1,g-3):g].any(1)      # registered in an earlier row
        fx=d.groupby(['GW','fixture','tid']).agg(xg=('expected_goals','sum'),home=('was_home','first'),opp=('opponent_team','first')).reset_index()
        z.g=defaultdict(list);z.xg={}
        for r in fx.itertuples():
            z.g[r.GW,int(r.tid)].append((int(r.opp),1.1 if str(r.home)=='True' else .9));z.xg[r.fixture,int(r.tid)]=(r.GW,int(r.opp),r.xg)
    def ratings(z,g):
        a,d=defaultdict(list),defaultdict(list)
        for (f,t),(q,o,x) in z.xg.items():
            if q<g:a[t].append(x);d[o].append(x)
        mu=np.mean([x for v in a.values() for x in v]);return tuple({t:(sum(v[t])+6*mu)/(len(v[t])+6)/mu for t in range(1,21)} for v in(a,d))
def ridge(X,y,pen=50.):
    mu,sd=X.mean(0),X.std(0);sd[sd==0]=1;mu[0],sd[0]=0,1;Z=(X-mu)/sd;P=np.eye(Z.shape[1])*pen;P[0,0]=0
    w=np.linalg.solve(Z.T@Z+P,Z.T@y);return lambda A:((A-mu)/sd)@w
def build(D,g,h,minmin=30):
    """features known before gameweek g (fixture list is the final one: postponements are known early)"""
    M,P,X,S=D.M[:,1:g],D.P[:,1:g],D.X[:,1:g],D.ST[:,1:g];ok=np.where((M[:,-5:].sum(1)>=minmin)&D.known[:,g])[0];A,DD=D.ratings(g)
    M,P,X,S=M[ok],P[ok],X[ok],S[ok];pos=D.pos[ok];tm=D.team[ok,g-1].astype(int);sm=M.sum(1);sp=P.sum(1);rate=np.zeros(len(ok))
    for k in(1,2,3,4):
        v=pos==k
        if v.any():rate[v]=(sp[v]+sp[v].sum()/sm[v].sum()*900)/(sm[v]+900)
    nf=np.ones((len(ok),h));ease=np.ones((len(ok),h))                       # future fixtures: unknown here, so neutral
    past=np.array([sum(len(D.g[w,t]) for w in range(1,g)) for t in tm]);past5=np.array([max(1,sum(len(D.g[w,t]) for w in range(max(1,g-5),g))) for t in tm])
    hot=np.stack([pos==1,pos==2,pos==4],1).astype(float);o=np.ones((len(ok),1))
    xm=np.hstack([o,M[:,-5:]/90,(sm/(g-1)/90)[:,None],(S[:,-5:].sum(1)/5)[:,None],S[:,-1:],o,M[:,-1:]/90,(D.val[ok,g-1]/10)[:,None],hot])
    r=dict(ok=ok,g=np.full(len(ok),g),pos=pos,rate=rate,sm=sm,season=sp/(g-1)*h,form=P[:,-5:].sum(1)/5*h,m3=M[:,-3:].sum(1)/3,base=rate*M[:,-3:].sum(1)/3*h,xgi=X.sum(1)/sm*90,cost=D.val[ok,g-1]/10,nf=nf,ease=ease,xm=xm,hot=hot,past=past,sp=sp,m5f=M[:,-5:].sum(1)/past5)
    if g+h-1<=D.N:r['y']=D.P[ok][:,g:g+h].sum(1);r['ym']=D.M[ok][:,g:g+h].sum(1)/h;r['ymf']=D.M[ok][:,g:g+h].sum(1)/np.maximum(nf.sum(1),1)
    return r
cat=lambda L:{k:np.concatenate([x[k] for x in L]) for k in L[0]}
def points(r,em,h,v):
    o=np.ones(len(em))
    if v=='1.1':s=r['rate']*em*h;fix=r['ease'].sum(1)/h;n=h
    else:n=r['nf'].sum(1);s=r['rate']*em*n;fix=np.where(n>0,r['ease'].sum(1)/np.maximum(n,1),1.)
    k=h if v=='1.1' else n;seas=r['season'] if v=='1.1' else r['sp']/np.maximum(r['past'],1)*n
    return np.column_stack([o,s,seas,r['xgi']*em/90*k,r['cost'],(fix-1)*s,em/90,r['hot']]+([] if v=='1.1' else [n/h]))
def fit(tr,h,v):
    fm=ridge(tr['xm'],tr['ym'] if v=='1.1' else tr['ymf']);em=np.clip(fm(tr['xm']),0,90);fp=ridge(points(tr,em,h,v),tr['y'])
    def pred(r):
        em=np.clip(fm(r['xm']),0,90);p=fp(points(r,em,h,v))
        if v!='1.1':p=np.where(r['nf'].sum(1)==0,0,p)
        return p,em
    return pred

def season(s):
    d=pd.read_csv(fetch(s,'gws/merged_gw.csv'),on_bad_lines='skip',low_memory=False);d=d[d.position.isin(POS)].copy();d['pos']=d.position.map(POS);d=d.drop_duplicates(['element','fixture']).copy();d['GW']=pd.to_numeric(d.GW)
    d['derived']=0
    if s in('2020-21','2021-22','2022-23'):
        d['expected_goals']=d.goals_scored;d['expected_goal_involvements']=d.goals_scored+d.assists;d['starts']=(d.minutes>=60).astype(int);d['derived']=1
    for c in('minutes','total_points','expected_goal_involvements','expected_goals','starts','value'):d[c]=pd.to_numeric(d[c],errors='coerce')
    t=pd.read_csv(fetch(s,'teams.csv'));d['tid']=d.team.map(dict(zip(t.name,t.id)));return d
Data=BaseData
def extra(D,r,g,k):
    """k: set of feature groups"""
    ok=r['ok'];M=D.M[ok][:,1:g];S=D.ST[ok][:,1:g];app=(M>0);na=np.maximum(app.sum(1),1);o=[]
    st=S>0
    if 'ret' in k:
        z=np.zeros(len(ok))
        for c in range(1,min(7,g)):z+=(M[:,-c]==0)*(z==c-1)
        o+=[(S.sum(1)/na),M.sum(1)/na/90,z/5,((M[:,-1]>0)&((M[:,-6:-1]==0).sum(1)>=3)).astype(float)]
        # level before a recent absence: start share over the last 8 appearances
        lv=np.array([st[i][app[i]][-8:].mean() if app[i].any() else 0 for i in range(len(ok))]);o.append(lv)
    return np.column_stack(o) if o else np.zeros((len(ok),0))
def logit(X,y,pen=20.,it=12):
    mu,sd=X.mean(0),X.std(0);sd[sd==0]=1;mu[0],sd[0]=0,1;Z=(X-mu)/sd;w=np.zeros(Z.shape[1]);P=np.eye(len(w))*pen;P[0,0]=0
    for _ in range(it):
        p=1/(1+np.exp(-np.clip(Z@w,-20,20)));W=p*(1-p)+1e-6;w=w-np.linalg.solve((Z.T*W)@Z+P,Z.T@(p-y)+P@w)
    return lambda A:1/(1+np.exp(-np.clip((A-mu)/sd@w,-20,20)))
def prepare(D,g,h,k):
    r=build(D,g,h);r['ex']=extra(D,r,g,k);ok=r['ok'];M,S=D.M[ok][:,1:g],D.ST[ok][:,1:g];s=(S>0);ns=s.sum(1);sub=(M>0)&~s;nb=sub.sum(1)
    r['ms']=((M*s).sum(1)+82*4)/(ns+4);r['mb']=((M*sub).sum(1)+20*4)/(nb+4);r['xm2']=np.hstack([r['xm'],r['ex']]);app=(M>0)
    last=M[:,-2:].sum(1)>0;gap=np.array([any((M[i,j:j+3]==0).all() and S[i,:j].sum()>=3 for j in range(max(0,g-8),g-3)) for i in range(len(ok))]);r['returning']=last&gap
    if g+h-1<=D.N:
        q=slice(g,g+h);r['ys']=(D.ST[ok][:,q]>0).mean(1);r['yb']=((D.M[ok][:,q]>0)&(D.ST[ok][:,q]==0)).mean(1)
    return r
def fitm(tr,h,two,crowd):
    if two:
        a=logit(tr['xm2'],tr['ys']);b=logit(tr['xm2'],tr['yb']);em=lambda r:np.clip(a(r['xm2'])*r['ms']+b(r['xm2'])*r['mb'],0,90)
    else:
        f=ridge(tr['xm2'],tr['ym']);em=lambda r:np.clip(f(r['xm2']),0,90)
    X=lambda r:np.hstack([points(r,em(r),h,'1.1')]+([r['ex'][:,-2:]] if crowd else []));p=ridge(X(tr),tr['y']);return lambda r:(p(X(r)),em(r))
VAR={'v1.2 signals':((),0,0),'v1.4 (+returning)':(('ret',),0,0)}
def walk(s,h,var,step=1):
    D=Data(s);k,two,cr=VAR[var];W={g:prepare(D,g,h,k) for g in range(7,D.N+2-h) if any(D.g[g,t] for t in range(1,21))};T=[]
    for g in W:
        tr=[W[q] for q in W if q+h<=g]
        if len(tr)<2:continue
        r=dict(W[g]);r['p'],r['em']=fitm(cat(tr),h,two,cr)(r);T.append(r)
    return cat(T)

FO=[(d,m,10-d-m) for d in(3,4,5) for m in(2,3,4,5) if 1<=10-d-m<=3]
SL=np.array([1]*2+[2]*5+[3]*5+[4]*3)
def value(V,bench=.1):
    """V: (...,15) projections in slot order -> best XI + captain + 10% of bench"""
    g=V[...,:2].max(-1);d=-np.sort(-V[...,2:7],-1);m=-np.sort(-V[...,7:12],-1);f=-np.sort(-V[...,12:],-1);cd,cm,cf=d.cumsum(-1),m.cumsum(-1),f.cumsum(-1)
    b=g+np.max(np.stack([cd[...,a-1]+cm[...,c-1]+cf[...,e-1] for a,c,e in FO]),0);return b*(1-bench)+V.sum(-1)*bench+V.max(-1)
def start(D,V,g,rng,budget=1000):
    """a plausible starting squad: greedy on noisy projections within budget and club limits"""
    c=D.val[:,g];lst=D.known[:,g];u=V[g].sum(1)+rng.normal(0,3,len(c));u[~lst]=-99;lam=.0
    for lam in np.arange(0,.6,.01):
        sq=[];cnt=defaultdict(int)
        for k,nk in((1,2),(2,5),(3,5),(4,3)):
            w=0
            for i in np.argsort(-(u-lam*c)):
                if D.pos[i]==k and lst[i] and cnt[D.team[i,g]]<3:
                    sq.append(i);cnt[D.team[i,g]]+=1;w+=1
                    if w==nk:break
        if c[sq].sum()<=budget:return np.array(sq),budget-c[sq].sum()
def play(D,V,g,sq):
    v=V[g][sq,0];mn=D.M[sq,g];pt=D.P[sq,g];best=None
    idx={k:sorted(np.where(SL==k)[0],key=lambda j:-v[j]) for k in(1,2,3,4)}
    for a,c,e in FO:
        x=idx[1][:1]+idx[2][:a]+idx[3][:c]+idx[4][:e];s=v[x].sum()
        if best is None or s>best[0]:best=(s,x)
    xi=best[1];cap=sorted(xi,key=lambda j:-v[j])[:2];bench=sorted([j for j in range(15) if j not in xi],key=lambda j:-v[j]);use=list(xi)
    for j in xi:
        if mn[j]==0:
            for b in bench:
                if mn[b]>0 and b not in use:
                    t=[q for q in use if q!=j]+[b];n=[sum(SL[q]==k for q in t) for k in(1,2,3,4)]
                    if n[0]==1 and n[1]>=3 and n[2]>=2 and n[3]>=1:use=t;break
    c=cap[0] if mn[cap[0]]>0 else cap[1];return pt[use].sum()+(pt[c] if c in use else 0)
def moves(D,V,g,sq,buy,bank,two):
    """best single and best pair: (4-GW gain, squad, purchase prices, bank)"""
    Vg=V[g];c=D.val[:,g];own=set(sq);now=c[sq];sell=np.where(now>buy,buy+(now-buy)//2,now);base=value(Vg[sq].T).sum();tm=D.team[:,g];T=Vg.sum(1);pool={}
    for k in(1,2,3,4):
        z=np.where((D.pos==k)&D.known[:,g])[0];z=np.array([i for i in z if i not in own]);a=z[np.argsort(-T[z])[:12]];b=z[np.argsort(-T[z]/c[z])[:5]];pool[k]=np.unique(np.r_[a,b])
    J,I=zip(*[(j,i) for j in range(15) for i in pool[SL[j]]]);J,I=np.array(J),np.array(I);cost=c[I]-sell[J]
    def ev(S,co):
        t=np.sort(tm[S],1);ok=(co<=bank)&~(t[:,3:]==t[:,:-3]).any(1);S,ix=S[ok],np.where(ok)[0]
        if not len(S):return None
        v=value(Vg[S].transpose(0,2,1)).sum(1)-base;q=v.argmax();return v[q],ix[q]
    S=np.repeat(sq[None],len(J),0);S[np.arange(len(J)),J]=I;r=[(0.,sq,buy,bank)]
    def mk(g_,js,is_):
        s2,b2=sq.copy(),buy.copy();s2[js]=is_;b2[js]=c[is_];return(g_,s2,b2,bank-(c[is_]-sell[js]).sum())
    e=ev(S,cost)
    if e is None:return r
    r.append(mk(e[0],J[e[1]:e[1]+1],I[e[1]:e[1]+1]))
    if two:
        a,b=np.triu_indices(len(J),1);ok=(J[a]!=J[b])&(I[a]!=I[b])&(cost[a]+cost[b]<=bank);a,b=a[ok],b[ok]
        if len(a):
            gain=value(Vg[S].transpose(0,2,1)).sum(1);o=np.argsort(-(gain[a]+gain[b]))[:6000];a,b=a[o],b[o]
            P=np.repeat(sq[None],len(a),0);P[np.arange(len(a)),J[a]]=I[a];P[np.arange(len(a)),J[b]]=I[b];e=ev(P,cost[a]+cost[b])
            if e:r.append(mk(e[0],np.array([J[a[e[1]]],J[b[e[1]]]]),np.array([I[a[e[1]]],I[b[e[1]]]])))
    return r

SE=['2020-21','2021-22','2022-23','2023-24','2024-25','2025-26']
def job(a):
    s,h,v=a;T=walk(s,h,v);e=T['p']-T['y'];m=T['em']-T['ym'];R=T['returning']
    return s,h,v,len(e),(e**2).mean(),np.corrcoef(T['p'],T['y'])[0,1],abs(m).mean(),m.mean(),(e[R]**2).mean(),e[R].mean(),abs(m[R]).mean(),m[R].mean(),R.sum(),((T['season']-T['y'])**2).mean()
def accuracy():
    with Pool(2) as P:O=P.map(job,[(s,h,v) for h in(1,4) for v in VAR for s in SE],chunksize=1)
    for s in SE:D=Data(s);print(f"{s}: {D.N} gameweeks, {len(D.pos)} players, {'DERIVED goals and assists (xG missing)' if s<'2023' else 'observed xG'}; rounds without matches: {[g for g in range(1,D.N+1) if not any(D.g[g,t] for t in range(1,21))] or 'none'}")
    for h in(1,4):
        print(f'\nNext {h} gameweek(s): typical error (RMSE)');print(f"{'method':20}",*(f'{s:>8}' for s in SE),'     all   corr  bias-returning  minutes-MAE  predictions')
        for v in VAR:
            z=[o for o in O if o[1]==h and o[2]==v];n=np.array([o[3] for o in z]);nr=np.array([o[12] for o in z]);print(f'{v:20}',*(f'{o[4]**.5:8.3f}' for o in z),f'{np.average([o[4] for o in z],weights=n)**.5:8.3f}{np.average([o[5] for o in z],weights=n):7.3f}{np.average([o[9] for o in z],weights=nr):12.2f}{np.average([o[6] for o in z],weights=n):15.1f}{n.sum():13}')
        print(f"{'season average':20}",*(f'{o[13]**.5:8.3f}' for o in z),f'{np.average([o[13] for o in z],weights=n)**.5:8.3f}')

def prep2(a):
    s,var=a;D=Data(s);n=len(D.pos);out={};k,two,cr=VAR[var];W={h:{g:prepare(D,g,h,k) for g in range(7,D.N+2-h) if any(D.g[g,t] for t in range(1,21))} for h in(1,4)}
    for g in range(10,D.N+1):
        if not any(D.g[g,t] for t in range(1,21)):continue
        a_=np.zeros(n);r1=prepare(D,g,1,k);tr=[W[1][q] for q in W[1] if q+1<=g];a_[r1['ok']]=fitm(cat(tr),1,two,cr)(r1)[0];V=np.zeros((n,4));V[:,0]=np.maximum(a_,0);tr4=[W[4][q] for q in W[4] if q+4<=g]
        if g+3<=D.N and tr4:
            r4=prepare(D,g,4,k);b=np.zeros(n);b[r4['ok']]=fitm(cat(tr4),4,two,cr)(r4)[0];rest=np.maximum(b-a_,0);e=np.zeros((n,3));e[r4['ok']]=r4['ease'][:,1:];t=e.sum(1,keepdims=True);V[:,1:]=rest[:,None]*np.divide(e,t,out=np.zeros_like(e),where=t>0)
        else:
            for j in range(1,min(4,D.N-g+1)):V[:,j]=V[:,0]                     # late season: repeat this week
        out[g]=V
    return (s,var),(D,out)
def rank4(x):return np.repeat(np.asarray(x,float)[:,None],4,1)
NEW='v1.4 (+returning)';GRID=(0.,1.,2.,2.5,3.,4.,5.);TRAIN,TEST=SE[:3],SE[3:]
POL={'do nothing':None,'buy form (last 5)':('form',True,1.,None),'buy season average':('avg',True,.5,None),**{f'optimizer, {t:g}+':('model',True,t,None) for t in GRID},'previous policy (2.5+, hits 7+)':('model',True,2.5,3.)}
def run(a):
    s,seed=a;D,V=C[s];rng=np.random.default_rng(seed);sq0,b0=start(D,V,10,rng);o={}
    for nm,p in POL.items():
        sq,buy,bank,ft,tot,nt=sq0.copy(),D.val[sq0,10].copy(),b0,1,0,0
        for g in range(10,D.N+1):
            if g not in V:continue                                                       # a round with no matches at all
            if p and g>10:
                k,two,bar,margin=p
                U=V if k=='model' else {g:rank4(D.P[:,max(1,g-5):g].sum(1)/5 if k=='form' else D.P[:,1:g].sum(1)/(g-1)*(D.M[:,max(1,g-3):g].sum(1)>=90))}
                m=moves(D,U,g,sq,buy,bank,two);best=(0,0.)
                for j in range(1,len(m)):
                    paid=max(0,j-ft)
                    if paid and margin is None:continue
                    need=max(bar,.01)*j+(paid*(4+margin-bar) if paid else 0)
                    if m[j][0]>=need and m[j][0]-need>=best[1]:best=(j,m[j][0]-need)
                j=best[0]
                if j:_,sq,buy,bank=m[j];tot-=4*max(0,j-ft)
                nt+=j;ft=min(5,max(0,ft-j)+1)
            tot+=play(D,V,g,sq)                                                          # same line-up rule for everyone
        o[nm]=(float(tot),nt)
    return s,seed,o
def captains():
    T=defaultdict(dict)
    for s in SE:
        D,V=C[s];h=next((i for i,n in D.name.items() if 'Haaland' in str(n)),None) if s>='2022-23' else None;P=defaultdict(list)
        for g in V:
            reg=(D.M[:,max(1,g-3):g].sum(1)>=180)&D.known[:,g];v=V[g][:,0];top=v.argmax();c={'top projection':top,'best season average':(D.P[:,1:g].sum(1)/np.maximum(1,(D.M[:,1:g]>0).sum(1))*reg).argmax(),'dearest regular':(np.nan_to_num(D.val[:,g-1])*reg).argmax()}
            if h is not None:c['Haaland always']=h;c['Haaland unless +1.0']=top if v[top]-v[h]>=1 else h
            for k,i in c.items():P[k].append(D.P[i,g])
        for k,x in P.items():T[k][s]=float(np.mean(x))
    print('CAPTAIN raw points per gameweek, GW10-38');print(f"{'rule':24}",*(f'{s:>8}' for s in SE),' 2022-26')
    for k,d in T.items():print(f'{k:24}',*(f"{d[s]:8.2f}" if s in d else '       -' for s in SE),f'{np.mean([d[s] for s in SE[2:]]):8.2f}')
def transfers(n):
    global C
    with Pool(2) as P:C=dict((a[0],b) for a,b in P.map(prep2,[(s,NEW) for s in SE],chunksize=1))
    captains()
    with Pool(2) as P:R=P.map(run,[(s,k) for s in SE for k in range(n)],chunksize=1)
    json.dump(R,open(CACHE_DIR/'transfers.json','w'));G={nm:[float(np.mean([o[nm][0]-o['do nothing'][0] for q,_,o in R if q==s]))/29 for s in SE] for nm in POL}
    print(f'\nTRANSFERS: points per gameweek above doing nothing, GW10-38, {n} starting squads a season ({len(R)} simulated seasons per rule)')
    print(f"{'rule':32}",*(f'{s:>8}' for s in SE),'   train    test  moves')
    for nm,x in G.items():print(f'{nm:32}',*(f'{v:8.2f}' for v in x),f'{np.mean(x[:3]):8.2f}{np.mean(x[3:]):8.2f}{np.mean([o[nm][1] for _,_,o in R]):7.0f}')
    opt_=[nm for nm in POL if nm.startswith('optimizer')];best=max(opt_,key=lambda nm:np.mean(G[nm][:3]));form=G['buy form (last 5)'];cur=G['optimizer, 2.5+'];prev=G['previous policy (2.5+, hits 7+)']
    print(f'\nTHRESHOLD, chosen on {TRAIN[0]} to {TRAIN[-1]} only: {best}')
    for nm in dict.fromkeys((best,'optimizer, 2.5+')):
        print(f'  {nm} on untouched {TEST[0]} to {TEST[-1]}:')
        for lab,b in(('doing nothing',[0]*6),('buying form',form),('the previous policy',prev)):
            d=[G[nm][i]-b[i] for i in(3,4,5)];print(f'    minus {lab:20}',*(f'{v:+.2f}' for v in d),f'mean {np.mean(d):+.2f}, better in {sum(v>0 for v in d)} of 3 seasons')
    d=[a-b for a,b in zip(cur,form)];print(f"\nAll six seasons, 2.5+ minus buying form: {' '.join(f'{v:+.2f}' for v in d)} mean {np.mean(d):+.2f}, better in {sum(v>0 for v in d)} of 6, t={np.mean(d)/(np.std(d,ddof=1)/6**.5):.2f}")
    print('PROVISIONAL: three test seasons are too few for a firm conclusion.')
def info():
    import platform;v=subprocess.run(['git','-C',str(CACHE_DIR/'source'),'log','-1','--format=%h %cI'],capture_output=True,text=True).stdout.strip();c=subprocess.run(['git','log','-1','--format=%h %cI'],capture_output=True,text=True).stdout.strip()
    print(f'Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__} | data vaastav/Fantasy-Premier-League {v} | code commit {c or "none"}')
if __name__=='__main__':
    c=sys.argv[1] if len(sys.argv)>1 else 'accuracy'
    for s in SE:fetch(s,'gws/merged_gw.csv');fetch(s,'teams.csv')   # before the workers start
    info()
    accuracy() if c=='accuracy' else transfers(int(sys.argv[2]) if len(sys.argv)>2 else 10)
