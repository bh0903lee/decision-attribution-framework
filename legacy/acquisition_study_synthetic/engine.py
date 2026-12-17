"""Ecological-model helpers used by glv_rows of design.py (development configuration only). run() below is not used in this
package: scripts/run_jobs.py calls design.run directly."""
from .common import AuditRows
import numpy as np
from .common import rk4,weights

def draw_models(rng,K):
    r=rng.uniform(.3,.8,(K,2)); A=-rng.uniform(.05,.3,(K,2,2))
    A[:,0,0]=-rng.uniform(.5,1.2,K); A[:,1,1]=-rng.uniform(.5,1.2,K)
    x=rng.uniform(.2,1.5,(K,2)); return r,A,x

def decode(u):
    r=.3+.5*u[:,:2]; A=-(.05+.25*u[:,2:6]).reshape(-1,2,2)
    A[:,0,0]=-(.5+.7*u[:,2]); A[:,1,1]=-(.5+.7*u[:,5])
    return r,A,.2+1.3*u[:,6:8]

def posterior(rng,K,counts,moves=2,observation_steps=20):
    """Tempered resample-move SMC; uniform box prior, symmetric random-walk MH."""
    u=rng.random((K,8))
    def likelihood(v):
        r,A,x=decode(v); t=trajectories(r,A,x,steps=observation_steps,record_every=max(1,observation_steps//10)); p=t/t.sum(2,keepdims=True)
        return (counts[None]*np.log(p)).sum((1,2))
    ll=likelihood(u); temp=0.; trace=[]
    for _ in range(100):
        if temp>=1-1e-12: break
        low,high=temp,1.
        for _ in range(35):
            mid=(low+high)/2; w=weights((mid-temp)*ll)
            if 1/(w@w)<K*.6: high=mid
            else: low=mid
        new=1. if 1-low<1e-8 else low; w=weights((new-temp)*ll)
        ix=rng.choice(K,size=K,p=w); u=u[ix].copy(); ll=ll[ix].copy()
        accepted=0
        for _ in range(moves):
            proposal=u+rng.normal(0,.06,u.shape); valid=np.all((proposal>0)&(proposal<1),axis=1)
            cand=ll.copy()
            if valid.any(): cand[valid]=likelihood(proposal[valid])
            accept=valid & (np.log(rng.random(K))<new*(cand-ll))
            u[accept]=proposal[accept]; ll[accept]=cand[accept]; accepted+=int(accept.sum())
        trace.append(dict(temperature=float(new),incremental_ess=float(1/(w@w)),acceptance=accepted/(K*moves)))
        temp=new
    if temp<1-1e-8: raise RuntimeError('SMC tempering failed to reach posterior')
    return (*decode(u),np.ones(K)/K,trace)

def trajectories(r,A,x,steps=100,dt=.05,record_every=10):
    values=[x.copy()]
    f=lambda y:y*(r+np.einsum('kij,kj->ki',A,y))
    for i in range(steps):
        x=rk4(f,x,dt)
        if not np.isfinite(x).all() or np.min(x)<=0: raise ValueError('Invalid ecological trajectory')
        if (i+1)%record_every==0: values.append(x.copy())
    return np.stack(values,axis=1)

def rewards(r,A,x,target=.8,cost=.01,amount=.4,horizon_steps=10):
    """Three feasible actions: no-op, add species1, remove species1 (floor .001)."""
    values=[]
    for delta in [0.,amount,-amount]:
        z=x.copy();z[:,0]=np.maximum(.001,z[:,0]+delta)
        terminal=trajectories(r,A,z,steps=horizon_steps,record_every=horizon_steps)[:,-1]
        values.append(-(terminal[:,0]-target)**2-cost*(delta!=0))
    return np.array(values).T

def value_of_information(R,w=None):
    w=np.ones(len(R))/len(R) if w is None else w
    return float(w@R.max(1)-np.max(w@R))

def assay_utility(w,logloads,R,sigma,criterion):
    # Deterministic Gaussian quadrature and exact averaging over finite posterior components.
    nodes,quad=np.polynomial.hermite.hermgauss(5); quad/=np.sqrt(np.pi)
    scores=[]
    for t in range(logloads.shape[1]):
        score=0.
        for k in range(len(w)):
            if w[k]<1e-10: continue
            for e,q in zip(nodes,quad):
                z=logloads[k,t]+np.sqrt(2)*sigma*e
                post=weights(np.log(np.maximum(w,1e-300))-.5*((z-logloads[:,t])/sigma)**2)
                value=float(np.max(post@R)) if criterion=='decision' else float(np.sum(post*np.log(np.maximum(post,1e-300))))
                score+=w[k]*q*value
        scores.append(score)
    return np.array(scores)

def run(c,out):
    if c.get('experiment')=='v5':
        from . import v5
        return v5.run(c,out)
    rows=AuditRows(out)
    for seed in c['seeds']:
        rng=np.random.default_rng(seed)
        base_r,base_A,base_x=draw_models(rng,1)
        for shift in c['misspecification']:
            try:
                rt,At,xt=base_r.copy(),base_A.copy(),base_x.copy()
                rt=rt*(1+shift)
                true=trajectories(rt,At,xt,steps=c.get('observation_steps',20),record_every=max(1,c.get('observation_steps',20)//10))[0]
                counts=np.array([rng.multinomial(c['depth'],p/p.sum()) for p in true])
                r,A,x,w,smc=posterior(rng,c['ensemble'],counts,observation_steps=c.get('observation_steps',20))
                traj=trajectories(r,A,x,steps=c.get('observation_steps',20),record_every=max(1,c.get('observation_steps',20)//10)); logw=np.log(w)
                reward_args=dict(target=c.get('target',.8),cost=c.get('action_cost',.01),amount=c.get('intervention',.4),horizon_steps=c.get('reward_steps',10))
                R=rewards(r,A,traj[:,-1],**reward_args); Rtrue=rewards(rt,At,true[-1:],**reward_args)[0]
                loads=np.log(traj.sum(2)); true_loads=np.log(true.sum(1))
                for sigma in c['noise']:
                    znoise=rng.normal()*sigma
                    choices={'none':None,'random':int(rng.integers(loads.shape[1])),
                             'information':int(assay_utility(w,loads,R,sigma,'information').argmax()),
                             'decision':int(assay_utility(w,loads,R,sigma,'decision').argmax())}
                    def outcome(t):
                        post=w if t is None else weights(logw-.5*((true_loads[t]+znoise-loads[:,t])/sigma)**2)
                        action=int((post@R).argmax()); return post,action,float(Rtrue.max()-Rtrue[action])
                    # Oracle reference: the assay time that minimizes realized regret (uses the truth; a bound on any timing rule).
                    choices['oracle_time']=int(min(range(loads.shape[1]),key=lambda t:(outcome(t)[2],t)))
                    for method,t in choices.items():
                        post,action,_=outcome(t)
                        rows.append(dict(seed=seed,misspecification=shift,noise=sigma,method=method,assay_time=t,action=action,
                                         status='OK',regret=float(Rtrue.max()-Rtrue[action]),no_assay_regret=float(Rtrue.max()-Rtrue[int((w@R).argmax())]),posterior_evpi=value_of_information(R,w),truth_optimal_action=int(Rtrue.argmax()),prior_ess=float(1/(w@w)),posterior_ess=float(1/(post@post)),
                                         assays=int(t is not None),truth_in_ensemble=False,smc_stages=len(smc),smc_min_incremental_ess=min(z['incremental_ess'] for z in smc),
                                         smc_mean_acceptance=float(np.mean([z['acceptance'] for z in smc]))))
                np.savez_compressed(out/f'{seed}_{shift}.npz',r=r,A=A,x=x,rt=rt,At=At,xt=xt,counts=counts,logw=logw,rewards=R,true_rewards=Rtrue)
            except (RuntimeError,ValueError,FloatingPointError) as error:
                rows.append(dict(seed=seed,misspecification=shift,status='INFERENCE_FAILURE',error=str(error)))
    return rows
