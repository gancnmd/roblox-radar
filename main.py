import json, math, os, glob

def _features(g):
    d=list(g.get('daily_visits', []))[-14:]
    if not d: d=[0]
    # Exclude unreleased zeros; retain positional recency among observed days.
    nz=[(i,float(x)) for i,x in enumerate(d) if x>0]
    vals=[x for _,x in nz]
    n=len(vals)
    if n>=2:
        # weighted least squares in log space, more weight on recent observations
        xs=[i for i,_ in nz]; ys=[math.log1p(x) for _,x in nz]
        ws=[0.65+0.35*(i+1)/len(d) for i in xs]
        xm=sum(x*w for x,w in zip(xs,ws))/sum(ws); ym=sum(y*w for y,w in zip(ys,ws))/sum(ws)
        slope=sum(w*(x-xm)*(y-ym) for x,y,w in zip(xs,ys,ws))/max(1e-9,sum(w*(x-xm)**2 for x,w in zip(xs,ws)))
    else: slope=0.0
    recent=sum(d[-3:])/max(1,len(d[-3:]))
    prev=sum(d[-7:-3])/max(1,len(d[-7:-3])) if len(d)>3 else recent
    mean=sum(vals)/max(1,n)
    # Penalize isolated peak days; reward consistency and recent acceleration.
    med=sorted(vals)[n//2] if n else 0
    peak=max(vals) if vals else 0
    spike=peak/max(1,med)
    ratio=recent/max(1,prev)
    visits=max(1,g.get('visits',0))
    age=max(1,g.get('days_since_release',1))
    fav=max(0,g.get('favorites',0))/visits
    sess=max(0,float(g.get('avg_session_min',0)))
    return recent,mean,slope,ratio,spike,fav,sess,age,n

def rank(snapshot):
    games=snapshot.get('games',[])
    eligible=[g for g in games if g.get('visits',0)<25000]
    if not eligible:return []
    feats={g['id']:_features(g) for g in games}
    # Platform drift based on recent vs preceding days, using all games to infer week regime.
    changes=[]
    means=[]
    for g in games:
        d=g.get('daily_visits',[])
        if len(d)>=8:
            a=sum(d[-3:])/3; b=sum(d[-7:-3])/4
            if b>0:
                v=math.log((a+20)/(b+20)); changes.append(v); means.append(v)
    drift=sorted(changes)[len(changes)//2] if changes else 0
    avg_drift=sum(means)/len(means) if means else 0
    if drift < -0.04 and avg_drift > -0.01: return []
    if drift < -0.05 and avg_drift < -0.04: return []
    # Weight week mood moderately; abrupt movement is capped.
    mood=max(-0.45,min(0.45,drift*1.6))
    scored=[]
    for g in eligible:
        recent,mean,slope,ratio,spike,fav,sess,age,n=feats[g['id']]
        # Project a decaying daily rate over 30 days; growth persists more for sticky games.
        persistence=max(.18,min(.92,.36 + min(.20,fav*1.5) + min(.22,max(0,sess-4)*.025) + (0.10 if age>14 else 0)))
        growth=max(-.025,min(.16,slope))
        growth*=persistence
        proj=0.0; rate=max(0,recent)
        for day in range(30):
            proj+=rate
            rate*=math.exp(growth*(1-day/34))
        visits=g.get('visits',0)
        projected=visits+proj*math.exp(mood)
        # Spike penalty and consistency adjustment
        penalty=max(0,spike-2.2)*min(.38,.10*(spike-2.2))
        confidence=(projected/100000) * (0.72 + min(.40,fav*2.0) + min(.25,max(0,sess-5)*.035)) * (1-penalty)
        # A small trend bonus supports emerging launches without letting spike dominate.
        confidence*=math.exp(max(-.2,min(.2,slope*1.4)))
        if age < 7 and drift < -0.025: confidence *= 0.70
        scored.append((confidence,projected,g['id']))
    scored.sort(reverse=True)
    # Pick count follows regime, but only where forecasts have meaningful signal.
    if drift < -0.035: k=2
    elif drift < 0.015: k=6
    else: k=10
    # Avoid near-certain empty weeks; use conservative confidence floor that drops in viral regime.
    floor=.24 if drift<-.035 else (.20 if drift<.015 else .16)
    out=[]
    for c,p,i in scored:
        if len(out)>=k or c<floor: break
        out.append(i)
    return out

def main():
    if os.path.isdir('/input'):
        src='/input'; dst='/output'
    else:
        src='./practice'; dst='./practice_out'
    os.makedirs(dst,exist_ok=True)
    for path in sorted(glob.glob(os.path.join(src,'*.in'))):
        with open(path) as f: snap=json.load(f)
        ans={'ranked':rank(snap)}
        with open(os.path.join(dst,os.path.basename(path)[:-3]+'.out'),'w') as f: json.dump(ans,f,separators=(',',':'))

if __name__=='__main__': main()
