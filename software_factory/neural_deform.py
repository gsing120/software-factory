"""Lawful neural deformable physics, clean-room.

NeDO verification (primary, github.com/zhojyu/nedo, read 2026-12-21):
Apache-2.0 code + pretrained checkpoint checkpoints/2026-12-05.pt,
self-supervised 500k steps, 15 garments/56 motions, 48m47s RTX4090,
Linux CUDA12. Training data HOOD/ContourCraft/VTO/SMPL separate
licences; SMPL non-commercial. No NeDO code/weights/data copied here.
Idea only: learned iterative step + penetration-free projection.
Our tiny MLP trains on OUR XPBD cloth_tear rollouts, predicts a
bounded correction + fracture risk; deterministic XPBD + collision
projection always verify, neural can never tear or interpenetrate.
Uses: human cloth, soft organ (volume-preserving), fracture,
futuristic classroom props (robot arms, platforms, organ models).
"""
from __future__ import annotations
import json, math, random, time
from dataclasses import dataclass, field
from .cloth_tear import TearCloth, make_hoodie_panel, tear_features

def _clamp(v,a,b): return a if v<a else b if v>b else v

@dataclass
class Collider:
    kind:str="sphere"; center:tuple=(0,0,0); radius:float=0.12
    half:tuple=(0.2,0.2,0.2); axis:tuple=(0,1,0); length:float=0.5
    def project(self,p,margin=0.004):
        x,y,z=p; cx,cy,cz=self.center
        if self.kind=="sphere":
            d=(x-cx,y-cy,z-cz); n=math.sqrt(sum(v*v for v in d)) or 1e-9
            r=self.radius+margin
            return p if n>=r else (cx+d[0]/n*r,cy+d[1]/n*r,cz+d[2]/n*r)
        if self.kind=="box":
            hx,hy,hz=[h+margin for h in self.half]
            if abs(x-cx)<hx and abs(y-cy)<hy and abs(z-cz)<hz:
                pens=[(hx-abs(x-cx),0),(hy-abs(y-cy),1),(hz-abs(z-cz),2)]
                pen,ax=min(pens); q=list(p); q[ax]=self.center[ax]+(self.half[ax]+margin)*(1 if p[ax]>=self.center[ax] else -1); return tuple(q)
            return p
        # capsule segment center +- axis*length/2
        ax,ay,az=self.axis; t=_clamp((x-cx)*ax+(y-cy)*ay+(z-cz)*az,-self.length/2,self.length/2)
        q=(cx+ax*t,cy+ay*t,cz+az*t); return Collider("sphere",q,self.radius).project(p,margin)
    def penetration(self,p):
        q=self.project(p,0.0); return math.dist(p,q)

class TinyMLP:
    """8->24->4 tanh MLP, Adam, stdlib. Outputs dx,dy,dz,fracture."""
    def __init__(self,seed=7,hidden=24):
        r=random.Random(seed); self.h=hidden
        self.W1=[[r.gauss(0,0.4) for _ in range(8)] for _ in range(hidden)]; self.b1=[0.0]*hidden
        self.W2=[[r.gauss(0,0.2) for _ in range(hidden)] for _ in range(4)]; self.b2=[0.0]*4
    def forward(self,x):
        h=[math.tanh(sum(w*xi for w,xi in zip(row,x))+b) for row,b in zip(self.W1,self.b1)]
        return [sum(w*hi for w,hi in zip(row,h))+b for row,b in zip(self.W2,self.b2)],h
    def predict(self,x): return self.forward(x)[0]
    def train(self,data,epochs=300,lr=0.01):
        # Adam on flattened params via numeric-free backprop
        params=[]
        def flat():
            return [v for row in self.W1 for v in row]+self.b1+[v for row in self.W2 for v in row]+self.b2
        def unflat(p):
            i=0
            for r in range(self.h):
                for c in range(8): self.W1[r][c]=p[i]; i+=1
            for r in range(self.h): self.b1[r]=p[i]; i+=1
            for r in range(4):
                for c in range(self.h): self.W2[r][c]=p[i]; i+=1
            for r in range(4): self.b2[r]=p[i]; i+=1
        p=flat(); m=[0.0]*len(p); v=[0.0]*len(p); hist=[]
        for ep in range(epochs):
            grad=[0.0]*len(p); loss=0.0
            for x,y in data:
                out,h=self.forward(x); d=[2*(o-t)/len(data) for o,t in zip(out,y)]
                loss+=sum((o-t)**2 for o,t in zip(out,y))/len(data)
                # grad W2,b2
                idx=self.h*8+self.h
                for r in range(4):
                    for c in range(self.h): grad[idx+r*self.h+c]+=d[r]*h[c]
                idx+=4*self.h
                for r in range(4): grad[idx+r]+=d[r]
                dh=[sum(self.W2[r][c]*d[r] for r in range(4))*(1-h[c]**2) for c in range(self.h)]
                for r in range(self.h):
                    for c in range(8): grad[r*8+c]+=dh[r]*x[c]
                    grad[self.h*8+r]+=dh[r]
            for i in range(len(p)):
                m[i]=0.9*m[i]+0.1*grad[i]; v[i]=0.999*v[i]+0.001*grad[i]**2
                p[i]-=lr*(m[i]/(1-0.9**(ep+1)))/(math.sqrt(v[i]/(1-0.999**(ep+1)))+1e-8)
            unflat(p)
            if ep%50==0 or ep==epochs-1: hist.append(round(loss,6))
        return hist
    def to_json(self): return {"hidden":self.h,"W1":self.W1,"b1":self.b1,"W2":self.W2,"b2":self.b2,
        "params":self.h*8+self.h+4*self.h+4,"licence":"own weights, trained on own XPBD data"}

def rollout_data(n=120,seed=3):
    """Teacher: fine XPBD (substeps) vs coarse features -> correction."""
    data=[]; r=random.Random(seed)
    for k in range(n):
        c=make_hoodie_panel(10,12); c.grab(60,(r.uniform(-.2,.2),r.uniform(-.1,.3),r.uniform(0,.25))) if hasattr(c,'grab') else None
        for _ in range(6): c.step(1/60)
        f=list(tear_features(c))[:8]
        while len(f)<8: f.append(0.0)
        cen=[sum(p.pos[i] for p in c.points)/len(c.points) for i in range(3)]
        for _ in range(6): c.step(1/120)
        cen2=[sum(p.pos[i] for p in c.points)/len(c.points) for i in range(3)]
        torn=sum(1 for s in c.sticks if not s.alive)/max(1,len(c.sticks))
        data.append((f,[(cen2[i]-cen[i])*20 for i in range(3)]+[torn*4-1]))
    return data

def train_tiny(epochs=250):
    data=rollout_data(); split=int(len(data)*0.8)
    model=TinyMLP(); hist=model.train(data[:split],epochs=epochs)
    def rmse(ds):
        return math.sqrt(sum(sum((o-t)**2 for o,t in zip(model.predict(x),y)) for x,y in ds)/max(1,len(ds)))
    base=math.sqrt(sum(sum(t*t for t in y) for x,y in data[split:])/max(1,len(data[split:])))
    return model,{"train_rmse":round(rmse(data[:split]),5),"heldout_rmse":round(rmse(data[split:]),5),
        "zero_baseline_rmse":round(base,5),"history":hist,"samples":len(data)}

@dataclass
class NeuralDeform:
    model:TinyMLP=field(default_factory=TinyMLP); colliders:list=field(default_factory=list)
    max_corr:float=0.002
    def step(self,cloth:TearCloth,dt=1/60,substeps=1):
        for _ in range(substeps):
            cloth.step(dt/substeps)
            f=list(tear_features(cloth))[:8]+[0.0]*max(0,8-len(tear_features(cloth)))
            out=self.model.predict(f[:8])
            corr=tuple(_clamp(out[i],-1,1)*self.max_corr/substeps for i in range(3))
            for p in cloth.points:
                if p.pinned: continue
                q=tuple(p.pos[i]+corr[i] for i in range(3))
                for col in self.colliders: q=col.project(q)
                p.prev=tuple(p.prev[i]+(q[i]-p.pos[i]) for i in range(3)); p.pos=q
        return {"fracture_risk":round(1/(1+math.exp(-out[3])),4),"correction":corr,
                "max_penetration":max([c.penetration(p.pos) for c in self.colliders for p in cloth.points],default=0.0)}

def soft_organ_step(points,center,rest_volume,dt=1/60):
    """Volume-preserving soft organ: scale toward rest volume, no collapse."""
    cen=tuple(sum(p[i] for p in points)/len(points) for i in range(3))
    vol=sum(math.dist(p,cen)**3 for p in points)/len(points)
    s=_clamp((rest_volume/max(vol,1e-9))**(1/3),0.9,1.1)
    return [tuple(cen[i]+(p[i]-cen[i])*s for i in range(3)) for p in points]

def bench():
    model,metrics=train_tiny(epochs=120)
    out={"metrics":metrics,"params":model.to_json()["params"]}
    for name,fn in [("xpbd",lambda c:c.step(1/60)),
                    ("neural",lambda c:NeuralDeform(model,[Collider("sphere",(0,0.1,-0.18),0.15)]).step(c))]:
        c=make_hoodie_panel(24,28); t=time.perf_counter()
        for _ in range(30): fn(c)
        out[name+"_ms_step"]=round((time.perf_counter()-t)/30*1000,3)
        out[name+"_torn"]=sum(1 for s in c.sticks if not s.alive)
    return out

if __name__=="__main__":
    print(json.dumps(bench(),indent=1))
