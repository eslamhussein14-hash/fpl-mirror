#!/usr/bin/env python3
"""Backtests on three past seasons that were never used to build the model.

  python3 fpl_backtest.py holdout      projection accuracy, 2023-24 to 2025-26
  python3 fpl_backtest.py transfers 60 full-season transfer rules, 60 starting squads a season
  python3 fpl_backtest.py captains     captain rules

Needs numpy and pandas. Data: github.com/vaastav/Fantasy-Premier-League, downloaded once.
p1.1 is the live model without FPL's own projection and injury news, which these files
do not record as they stood. p1.2 counts minutes per fixture; it did not reduce error,
so it was not adopted live. 2022-23 is excluded: its xG starts mid-season.
Fixture lists are final ones, so postponements are known slightly early.
"""
import json, pathlib, subprocess, sys
from multiprocessing import Pool
import pandas as pd, numpy as np
from collections import defaultdict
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
def season(s):
    d=pd.read_csv(fetch(s,'gws/merged_gw.csv'),on_bad_lines='skip',low_memory=False);d=d[d.position.isin(POS)].copy();d['pos']=d.position.map(POS)
    d=d.drop_duplicates(['element','fixture'])
    for c in('minutes','total_points','expected_goal_involvements','expected_goals','starts','value','yellow_cards'):d[c]=pd.to_numeric(d[c],errors='coerce')
    t=pd.read_csv(fetch(s,'teams.csv'));nm=dict(zip(t.name,t.id));d['tid']=d.team.map(nm);return d
class Data:
    def __init__(z,s):
        d=season(s);z.s=s;z.N=int(d.GW.max());ids=sorted(d.element.unique());ix={e:i for i,e in enumerate(ids)};n=len(ids);d['i']=d.element.map(ix);G=z.N+1
        z.name=d.groupby('i').name.last().to_dict()
        f=lambda c:np.nan_to_num(d.pivot_table(index='i',columns='GW',values=c,aggfunc='sum').reindex(index=range(n),columns=range(G)).values)
        z.P,z.M,z.X,z.ST=f('total_points'),f('minutes'),f('expected_goal_involvements'),f('starts')
        z.val=d.pivot_table(index='i',columns='GW',values='value',aggfunc='first').reindex(index=range(n),columns=range(G)).ffill(axis=1).values
        z.pos=d.groupby('i').pos.last().reindex(range(n)).values.astype(int)
        z.team=d.pivot_table(index='i',columns='GW',values='tid',aggfunc='last').reindex(index=range(n),columns=range(G)).ffill(axis=1).bfill(axis=1).values
        z.listed=d.pivot_table(index='i',columns='GW',values='fixture',aggfunc='count').reindex(index=range(n),columns=range(G)).notna().values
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
    M,P,X,S=D.M[:,1:g],D.P[:,1:g],D.X[:,1:g],D.ST[:,1:g];ok=np.where((M[:,-5:].sum(1)>=minmin)&D.listed[:,g])[0];A,DD=D.ratings(g)
    M,P,X,S=M[ok],P[ok],X[ok],S[ok];pos=D.pos[ok];tm=D.team[ok,g].astype(int);sm=M.sum(1);sp=P.sum(1);rate=np.zeros(len(ok))
    for k in(1,2,3,4):
        v=pos==k
        if v.any():rate[v]=(sp[v]+sp[v].sum()/sm[v].sum()*900)/(sm[v]+900)
    q=range(g,g+h);nf=np.array([[len(D.g[w,t]) for w in q] for t in tm]);ease=np.array([[sum((DD[o] if p>=3 else 2-A[o])*k for o,k in D.g[w,t]) for w in q] for t,p in zip(tm,pos)])
    past=np.array([sum(len(D.g[w,t]) for w in range(1,g)) for t in tm]);past5=np.array([max(1,sum(len(D.g[w,t]) for w in range(max(1,g-5),g))) for t in tm])
    hot=np.stack([pos==1,pos==2,pos==4],1).astype(float);o=np.ones((len(ok),1))
    xm=np.hstack([o,M[:,-5:]/90,(sm/(g-1)/90)[:,None],(S[:,-5:].sum(1)/5)[:,None],S[:,-1:],o,M[:,-1:]/90,(D.val[ok,g]/10)[:,None],hot])
    r=dict(ok=ok,g=np.full(len(ok),g),pos=pos,rate=rate,sm=sm,season=sp/(g-1)*h,form=P[:,-5:].sum(1)/5*h,m3=M[:,-3:].sum(1)/3,base=rate*M[:,-3:].sum(1)/3*h,xgi=X.sum(1)/sm*90,cost=D.val[ok,g]/10,nf=nf,ease=ease,xm=xm,hot=hot,past=past,sp=sp,m5f=M[:,-5:].sum(1)/past5)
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
FO=[(d,m,10-d-m) for d in(3,4,5) for m in(2,3,4,5) if 1<=10-d-m<=3]
SL=np.array([1]*2+[2]*5+[3]*5+[4]*3)
def value(V,bench=.1):
    """V: (...,15) projections in slot order -> best XI + captain + 10% of bench"""
    g=V[...,:2].max(-1);d=-np.sort(-V[...,2:7],-1);m=-np.sort(-V[...,7:12],-1);f=-np.sort(-V[...,12:],-1);cd,cm,cf=d.cumsum(-1),m.cumsum(-1),f.cumsum(-1)
    b=g+np.max(np.stack([cd[...,a-1]+cm[...,c-1]+cf[...,e-1] for a,c,e in FO]),0);return b*(1-bench)+V.sum(-1)*bench+V.max(-1)
def prep(s):
    D=Data(s);n=len(D.pos);out={}
    W={h:{g:build(D,g,h) for g in range(7,D.N+2-h) if any(D.g[g,t] for t in range(1,21))} for h in(1,4)}
    for g in range(10,D.N+1):
        h4=min(4,D.N-g+1);p={}
        r1=build(D,g,1);tr=cat([W[1][q] for q in W[1] if q+1<=g]);a=np.zeros(n);a[r1['ok']]=fit(tr,1,'1.2')(r1)[0]
        V=np.zeros((n,4));V[:,0]=np.maximum(a,0)
        tr4=[W[4][q] for q in W[4] if q+4<=g]
        if g+3<=D.N and len(tr4)>=1:
            r4=build(D,g,4);b=np.zeros(n);b[r4['ok']]=fit(cat(tr4),4,'1.2')(r4)[0];rest=np.maximum(b-a,0);e=np.zeros((n,3));e[r4['ok']]=r4['ease'][:,1:];t=e.sum(1,keepdims=True);V[:,1:]=rest[:,None]*np.divide(e,t,out=np.zeros_like(e),where=t>0)
        else:
            for k in range(1,h4):
                tm=D.team[:,g];V[:,k]=V[:,0]*np.array([len(D.g[g+k,int(x)]) if x==x else 0 for x in tm])
        out[g]=V
    return D,out
def start(D,V,g,rng,budget=1000):
    """a plausible starting squad: greedy on noisy projections within budget and club limits"""
    c=D.val[:,g];lst=D.listed[:,g];u=V[g].sum(1)+rng.normal(0,3,len(c));u[~lst]=-99;lam=.0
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
        z=np.where((D.pos==k)&D.listed[:,g])[0];z=np.array([i for i in z if i not in own]);a=z[np.argsort(-T[z])[:12]];b=z[np.argsort(-T[z]/c[z])[:5]];pool[k]=np.unique(np.r_[a,b])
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
# policy: (two allowed, min gain 1st, min gain per extra free one, extra margin on top of 4 for a hit or None)
POL={'do nothing':None,'buy the player in form':'form','existing rules (2.5, hit 7)':(True,2.5,2.5,3.),'one transfer, any gain':(False,.01,0,None),'one transfer, gain 1+':(False,1.,0,None),'one transfer, gain 2.5+':(False,2.5,0,None),
 'two transfers, 1+ each':(True,1.,1.,None),'two transfers, 2.5+ each':(True,2.5,2.5,None),'two, 1+ each, hits if 4+':(True,1.,1.,0.),'two, 1+ each, hits if 7+':(True,1.,1.,3.),'one transfer, gain 4+':(False,4.,0,None)}
def season_run(a):
    s,seed=a;D,V=CACHE[s];rng=np.random.default_rng(seed);sq0,b0=start(D,V,10,rng);out={}
    for nm,p in POL.items():
        sq,buy,bank,ft=sq0.copy(),D.val[sq0,10].copy(),b0,1;tot=0;ntr=0;hit=0;w=[]
        for g in range(10,D.N+1):
            if not any(D.g[g,t] for t in range(1,21)):w.append(0);continue
            use=0
            if p=='form':
                F=D.P[:,max(1,g-5):g].sum(1).astype(float);U={g:np.repeat(F[:,None]/5,4,1)};m=moves(D,U,g,sq,buy,bank,False)
                if len(m)>1 and m[1][0]>1:_,sq,buy,bank=m[1];use=1
            elif p and g>10:
                two,t1,t2,hm=p;m=moves(D,V,g,sq,buy,bank,two);best=(0,0)
                for k in range(1,len(m)):
                    paid=max(0,k-ft)
                    if paid and hm is None:continue
                    need=t1+(k-1)*t2
                    if paid:need+=paid*(4+hm)-(t2 if k>1 else t1)*paid
                    if m[k][0]>=need and m[k][0]-need>=best[1]-1e-9:best=(k,m[k][0]-need)
                k=best[0]
                if k:_,sq,buy,bank=m[k];use=k;h_=4*max(0,k-ft);tot-=h_;hit+=h_
            x=play(D,V,g,sq);tot+=x;w.append(x);ntr+=use;ft=min(5,max(0,ft-use)+1)
        out[nm]=(tot,ntr,hit)
    return s,seed,out
def transfers(n):
    global CACHE
    with Pool(3) as P:CACHE=dict(zip(SE,P.map(prep,SE)))
    with Pool() as P:R=P.map(season_run,[(s,k) for s in SE for k in range(n)],chunksize=1)
    json.dump([(s,k,{a:list(map(float,b)) for a,b in o.items()}) for s,k,o in R],open(CACHE_DIR/'transfers.json','w'))
    print('points GW10-38, mean by season; per-GW gain over nothing; wins; transfers; hit pts')
    for nm in POL:
        d=np.array([o[nm][0]-o['do nothing'][0] for _,_,o in R]);b={s:round(np.mean([o[nm][0] for q,_,o in R if q==s])) for s in SE}
        print(f'{nm:30}',b,f"gain/GW {d.mean()/29:+.2f} (by season",[round(np.mean([o[nm][0]-o['do nothing'][0] for q,_,o in R if q==s])/29,2) for s in SE],f") wins {np.mean(d>0):.0%} transfers {np.mean([o[nm][1] for _,_,o in R]):.0f} hits {np.mean([o[nm][2] for _,_,o in R]):.0f}")

SE=['2023-24','2024-25','2025-26']
def holdout():
    sc=lambda p,y:(abs(p-y).mean(),((p-y)**2).mean()**.5,(p-y).mean(),np.corrcoef(p,y)[0,1])
    tot={}
    for s in('2023-24','2024-25','2025-26'):
        D=Data(s);print('\n',s,'GWs',D.N,'players',len(D.pos),'DGW team-weeks',sum(len(x)>1 for x in D.g.values()),'blank',20*D.N-len(D.g))
        for h in(1,4):
            W={g:build(D,g,h) for g in range(7,D.N+2-h) if any(D.g[g,t] for t in range(1,21))};T=[]
            for g in W:
                tr=[W[q] for q in W if q+h<=g]
                if len(tr)<2:continue
                tr=cat(tr);r=dict(W[g])
                for v in('1.1','1.2'):r['p'+v],r['em'+v]=fit(tr,h,v)(r)
                T.append(r)
            T=cat(T);odd=(T['nf']!=1).any(1);first=min(T['g']);nov=(T['g']-first)%h==0
            for lab,w in(('all',np.ones(len(odd),bool)),('normal GWs',~odd),('blank/double',odd),('non-overlapping',nov)):
                if w.sum()<30 or(h==1 and lab.startswith('non')):continue
                L=[]
                for k in('season','form','base','p1.1','p1.2'):
                    a=sc(T[k][w],T['y'][w]);L.append(f'{k} {a[1]:.2f}/{a[2]:+.2f}/{a[3]:.2f}');tot.setdefault((h,lab,k),[]).append((w.sum(),*a))
                print(f' h{h} {lab:15} n={w.sum():5}',' | '.join(L))
            if h==4:
                print('   by pos RMSE',{k:[round(sc(T[c][T['pos']==k],T['y'][T['pos']==k])[1],2) for c in('season','base','p1.1','p1.2')] for k in(1,2,3,4)},'mins MAE 1.1',round(abs(T['em1.1']-T['ym']).mean(),1),'1.2/fixture',round(abs(T['em1.2']-T['ymf']).mean(),1))
    print('\nPOOLED  MAE RMSE bias corr (row-weighted)')
    for k,v in tot.items():
        a=np.array(v);print(k,int(a[:,0].sum()),np.round([np.average(a[:,1],weights=a[:,0]),np.average(a[:,2]**2,weights=a[:,0])**.5,np.average(a[:,3],weights=a[:,0]),np.average(a[:,4],weights=a[:,0])],3))
def captains():
    T={}
    for s in SE:
        D,V=prep(s);hl=[i for i,n in D.name.items() if 'Haaland' in str(n)]
        for g in range(10,D.N+1):
            if not any(D.g[g,t] for t in range(1,21)):continue
            avg=D.P[:,1:g].sum(1)/np.maximum(1,(D.M[:,1:g]>0).sum(1))*(D.M[:,max(1,g-3):g].sum(1)>=180)*D.listed[:,g];cost=np.nan_to_num(D.val[:,g])*(D.M[:,max(1,g-3):g].sum(1)>=180)*D.listed[:,g]
            c={'top projection':V[g][:,0].argmax(),'best season average':avg.argmax(),'dearest regular':cost.argmax(),'Haaland':hl[0] if hl else None}
            for k,i in c.items():T.setdefault(k,{}).setdefault(s,[]).append(D.P[i,g])
            # switch rule
            h=hl[0];b=V[g][:,0].argmax()
            for th in(.5,1.,2.):T.setdefault(f'Haaland unless +{th}',{}).setdefault(s,[]).append(D.P[b if V[g][b,0]-V[g][h,0]>=th else h,g])
    print('captain raw points per GW');[print(f'{k:22}',{s:round(float(np.mean(v)),2) for s,v in d.items()},round(float(np.mean([x for v in d.values() for x in v])),2)) for k,d in T.items()]
if __name__=='__main__':
    c=sys.argv[1] if len(sys.argv)>1 else 'holdout'
    {'holdout':holdout,'captains':captains,'transfers':lambda:transfers(int(sys.argv[2]) if len(sys.argv)>2 else 20)}[c]()
