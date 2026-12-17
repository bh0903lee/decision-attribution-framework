"""Actual six-observation Bayesian P/N policies with bounded outcome truncation."""
import hashlib, importlib.util, json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, poisson, nbinom
ROOT=Path(__file__).resolve().parents[2]
manifest=json.loads((ROOT/'frozen_core/manifest.json').read_text())
frozen=ROOT/'frozen_core/design_core.py'
if hashlib.sha256(frozen.read_bytes()).hexdigest()!=manifest['sha256']: raise RuntimeError('Frozen core hash mismatch')
spec=importlib.util.spec_from_file_location('cohort_frozen_core',frozen); core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
TIMES=np.arange(-5,1)/10
DESIGNS=np.arange(1,10)/10
class NumericalFailure(RuntimeError): pass

def initial_counts(x):
 x=np.asarray(x,float)
 if x.shape!=(6,) or not np.isfinite(x).all() or np.any(x<0) or np.any(x!=np.floor(x)):raise ValueError('Six nonnegative integer initial counts required')
 return x

def grid(center,production=True):
 if production:return core.inventory_grid(center=center,scale=1.)
 z=np.linspace(-2,2,3);a,b,g=np.meshgrid(center+.35*z,.4*z,.6*z,indexing='ij');theta=np.c_[a.ravel(),b.ravel(),g.ravel()]
 w=norm.pdf(theta[:,0],center,.35)*norm.pdf(theta[:,1],0,.4)*norm.pdf(theta[:,2],0,.6)
 return theta,w/w.sum()

def actual_loss(action,target):return float(4*max(target-action,0)+max(action-target,0))
def avoidable_loss(action,target):return actual_loss(action,target)-4*max(target-200,0)

def select_design(risk,bound,rho):
 risk=np.asarray(risk);bound=np.asarray(bound);tau=max(1e-8,1e-10*rho)
 certified=[j for j in range(len(risk)) if all(risk[j]+bound[j]+tau<risk[k] for k in range(len(risk)) if k!=j)]
 cand=np.flatnonzero(risk<=np.min(risk+bound)+tau).tolist()
 chosen=certified[0] if certified else max(cand)
 return dict(index=int(chosen),rank_certified=bool(certified),ambiguity_candidates=cand,tolerance=tau)

class PolicyPair:
 """Construction sees ONLY I0. Actions receive ONE chosen datum, never full future records."""
 def __init__(self,i0,production=True,outcome_cap=20000):
  self.i0=initial_counts(i0);self.theta,prior=grid(float(np.log(self.i0.mean()+1)),production)
  self.production=production;self.cap=outcome_cap;self.loss=core.newsvendor_loss(core.inventory_rate(self.theta,1.,0),4.,1.)
  self.maxloss=np.max(self.loss,axis=1);self.beliefs={}
  for name,size in [('P',None),('N',10)]:
   logw=np.log(prior)+sum(core.count_logpmf(y,core.inventory_rate(self.theta,t,0),size) for y,t in zip(self.i0,TIMES))
   w=np.exp(logw-logsumexp(logw));expected=w@self.loss
   self.beliefs[name]={'size':size,'w':w,'logw':logw-logsumexp(logw),'rho':float(expected.min()),'none_action':int(np.argmin(expected))}
  self.designs={}
 def tail_bound(self,name,j,h):
  b=self.beliefs[name];lam=core.inventory_rate(self.theta,DESIGNS[j],0)
  tail=poisson.sf(h,lam) if b['size'] is None else nbinom.sf(h,b['size'],b['size']/(b['size']+lam))
  return float(np.dot(b['w']*self.maxloss,tail))
 def score(self):
  risks={name:[] for name in self.beliefs};bounds={name:[] for name in self.beliefs};hs=[]
  for j,t in enumerate(DESIGNS):
   lam=core.inventory_rate(self.theta,t,0)
   h=min(self.cap,max(core.mixture_count_quantile(b['w'],lam,b['size'],1-1e-10) for b in self.beliefs.values()))
   while True:
    bs={n:self.tail_bound(n,j,h) for n in self.beliefs}
    if all(bs[n]<=max(1e-8,1e-6*b['rho']) for n,b in self.beliefs.items()):break
    if h>=self.cap:raise NumericalFailure(f'Outcome risk bound failed at cap={h}, j={j}, bounds={bs}')
    h=min(self.cap,max(h+1,int(np.ceil(1.5*h))))
   hs.append(h)
   for name,b in self.beliefs.items():
    total=0.
    # Bounded-memory exact summation, shared support; no per-state renormalization.
    for start in range(0,h+1,512):
     ys=np.arange(start,min(start+512,h+1));mass=core.count_pmf_matrix(ys,lam,b['size'])
     total+=float(np.min((b['w'][:,None]*mass).T@self.loss,axis=1).sum())
    risks[name].append(total);bounds[name].append(bs[name])
  for name,b in self.beliefs.items():
   choice=select_design(risks[name],bounds[name],b['rho']);j=choice['index']
   self.designs[name]={**choice,'risks':risks[name],'risk_bounds':bounds[name],'outcome_high':hs,'epsilon':max(1e-8,1e-6*b['rho']),'rho':b['rho'],'evsi':max(0.,b['rho']-risks[name][j]),'evsi_interval':[max(0.,b['rho']-risks[name][j]-bounds[name][j]),max(0.,b['rho']-risks[name][j])]}
  return self.designs
 def action(self,name,j=None,value=None):
  b=self.beliefs[name]
  if j is None:return b['none_action']
  if value is None or value<0 or int(value)!=value:raise ValueError('One nonnegative integer observed outcome required')
  lw=b['logw']+core.count_logpmf(value,core.inventory_rate(self.theta,DESIGNS[j],0),b['size'])
  w=np.exp(lw-logsumexp(lw));return int(np.argmin(w@self.loss))
 def purchase(self,name,cost):
  if not self.designs:self.score()
  d=self.designs[name]
  # Rule: subjective finite-grid EVSI; equality/near tie -> no measurement.
  # Purchase rule: compare the lower end of the EVSI interval, so that the
  # truncation bound cannot make a worthless measurement look valuable (zero-EVSI case bought at price 0).
  return bool(d['evsi_interval'][0]>cost+d['tolerance'])

def evaluate_record(rec,production=True):
 pair=PolicyPair(rec['weeks'][:6],production);pair.score();out={k:rec[k] for k in ['source','stock_code','instance_id','start_week','split']}
 out['i0']=list(rec['weeks'][:6]);out['target']=int(rec['weeks'][15]);out['arms']={};out['diagnostics']=pair.designs
 for name in ['P','N']:
  j=pair.designs[name]['index'];a=pair.action(name,j,rec['weeks'][6+j]);q0=pair.action(name)
  out['arms'][name]={'action':a,'none_action':q0,'loss':actual_loss(a,out['target']),'none_loss':actual_loss(q0,out['target']),'avoidable_loss':avoidable_loss(a,out['target']),'design_index':j,'evsi':pair.designs[name]['evsi'],'evsi_lower':pair.designs[name]['evsi_interval'][0],'tolerance':pair.designs[name]['tolerance']}
 return out
