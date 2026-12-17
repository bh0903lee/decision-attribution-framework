"""Frozen, product-calibrated selectors and paired cluster summaries."""
import numpy as np

def features(i0):
 x=np.asarray(i0,float)
 if x.shape!=(6,) or not np.isfinite(x).all() or np.any(x<0) or np.any(x!=np.floor(x)):raise ValueError('Features require six finite nonnegative integer I0 counts')
 vd=float(np.sum(np.diff(x)**2)/max(np.sum(x[1:]+x[:-1]),1.))
 return np.array([np.log1p(x.mean()),np.log1p(vd)])

def cluster_bootstrap(values,products,resamples=10000,seed=2026101403):
 x=np.asarray(values,float);groups,idx=np.unique(np.asarray(products,str),return_inverse=True)
 if not len(groups):raise ValueError('Empty clustered sample')
 sums=np.bincount(idx,weights=x);ns=np.bincount(idx);rng=np.random.default_rng(seed);out=[]
 for k in range(0,resamples,256):
  sampled=rng.integers(len(groups),size=(min(256,resamples-k),len(groups)))
  out.extend((sums[sampled].sum(1)/ns[sampled].sum(1)).tolist())
 return np.array(out)

class Gate:
 def __init__(self,train,calibration,kind='main',resamples=5000):
  if kind not in ('main','mean_only','uncalibrated'):raise ValueError('Unknown gate')
  if not train or not calibration:raise ValueError('Training and calibration rows required')
  self.kind=kind;xt=np.array([features(r['i0']) for r in train]);self.cuts=np.median(xt,axis=0);self.low=xt.min(0);self.high=xt.max(0);self.cells={}
  for c in range(2 if kind=='mean_only' else 4):
   rows=[r for r in calibration if self.cell(features(r['i0']))==c and self.supported(features(r['i0']))]
   d=[r['arms']['N']['loss']-r['arms']['P']['loss'] for r in rows];products=[r['stock_code'] for r in rows];n=len(set(products));upper=None;mean=None
   if d:
    mean=float(np.mean(d))
    if n>=20:upper=float(np.quantile(cluster_bootstrap(d,products,resamples,2026101402+c),.99375))
   switch=n>=20 and (mean<0 if kind=='uncalibrated' else upper<0)
   self.cells[c]={'products':n,'mean_contrast':mean,'upper_99_375':upper,'switch_N':bool(switch)}
 def supported(self,x):return bool(np.all(x>=self.low)&np.all(x<=self.high))
 def cell(self,x):
  bits=x>self.cuts
  return int(bits[0]) if self.kind=='mean_only' else 2*int(bits[0])+int(bits[1])
 def choose(self,i0):
  x=features(i0)
  return 'N' if self.supported(x) and self.cells[self.cell(x)]['switch_N'] else 'P'
 def export(self):return {'kind':self.kind,'cuts':self.cuts.tolist(),'support_min':self.low.tolist(),'support_max':self.high.tolist(),'cells':self.cells}

def train_selectors(train,calibration,resamples=5000):
 gates={k:Gate(train,calibration,k,resamples) for k in ['main','mean_only','uncalibrated']}
 delta=np.mean([r['arms']['N']['loss']-r['arms']['P']['loss'] for r in calibration]);constant='N' if delta<0 else 'P'
 rate=float(np.mean([gates['main'].choose(r['i0'])=='N' for r in calibration]))
 return gates,constant,rate

def policy_losses(rows,gates,constant,mixture):
 result={k:[] for k in ['P','N','constant','main','mean_only','uncalibrated','uniform']}
 for r in rows:
  for k in ['P','N']:result[k].append(r['arms'][k]['loss'])
  result['constant'].append(r['arms'][constant]['loss'])
  for k,g in gates.items():result[k].append(r['arms'][g.choose(r['i0'])]['loss'])
  result['uniform'].append((1-mixture)*r['arms']['P']['loss']+mixture*r['arms']['N']['loss'])
 return {k:np.array(v) for k,v in result.items()}

def cvar(x):
 x=np.sort(np.asarray(x,float))[::-1];mass=.1*len(x)
 if not len(x):raise ValueError('Empty CVaR sample')
 whole=int(np.floor(mass));fraction=mass-whole
 return float((x[:whole].sum()+(fraction*x[whole] if fraction>0 else 0.))/mass)

def cvar_interval(x,products,resamples=10000,seed=2026101403):
 groups=sorted(set(products));indices=[np.flatnonzero(np.asarray(products)==g) for g in groups];rng=np.random.default_rng(seed);stats=[]
 for _ in range(resamples):
  chosen=rng.integers(len(groups),size=len(groups));ix=np.concatenate([indices[k] for k in chosen]);stats.append(cvar(np.asarray(x)[ix]))
 return np.quantile(stats,[.025,.975]).tolist()

def mixture_tail(p_losses,n_losses,prob):
 values=np.r_[p_losses,n_losses];weights=np.r_[np.full(len(p_losses),1-prob),np.full(len(n_losses),prob)];order=np.argsort(values)[::-1];v=values[order];w=weights[order];mass=.1*weights.sum();before=np.r_[0.,np.cumsum(w)[:-1]];used=np.minimum(w,np.maximum(mass-before,0.));return float(np.sum(v*used)/mass)

def mixture_distribution(p_losses,n_losses,prob,products,resamples):
 values=np.r_[p_losses,n_losses];weights=np.r_[np.full(len(p_losses),1-prob),np.full(len(n_losses),prob)];order=np.argsort(values);ix=np.searchsorted(np.cumsum(weights[order]),.5*weights.sum(),side='left');median=float(values[order[ix]])
 groups=sorted(set(products));indices=[np.flatnonzero(np.asarray(products)==g) for g in groups];rng=np.random.default_rng(2026101403);stats=[]
 for _ in range(resamples):
  selected=rng.integers(len(groups),size=len(groups));i=np.concatenate([indices[k] for k in selected]);stats.append(mixture_tail(p_losses[i],n_losses[i],prob))
 return {'mean':float(np.mean((1-prob)*p_losses+prob*n_losses)),'median':median,'cvar_0_9':mixture_tail(p_losses,n_losses,prob),'cvar_ci_95':np.quantile(stats,[.025,.975]).tolist(),'distribution_definition':'Exact P/N atom mixture, not distribution of conditional expected losses'}

def cost_curves(test,calibration,gates,S):
 result=[]
 for policy in ['P','N','main']:
  def arm(r):return gates['main'].choose(r['i0']) if policy=='main' else policy
  for p in [0.,.01,.03,.05,.10,.20]:
   cost=p*S
   def buys(a):return a['evsi_lower']>cost+a['tolerance']  # lower end of the EVSI interval (purchase rule)
   cal_rate=float(np.mean([buys(r['arms'][arm(r)]) for r in calibration]));values={'never':[],'always':[],'selective':[],'uniform_purchase':[]};n_buy=0
   for r in test:
    a=r['arms'][arm(r)];take=buys(a);n_buy+=int(take)
    values['never'].append(a['none_loss']);values['always'].append(a['loss']+cost);values['selective'].append(a['loss']+cost if take else a['none_loss']);values['uniform_purchase'].append(cal_rate*(a['loss']+cost)+(1-cal_rate)*a['none_loss'])
   result.append({'policy':policy,'price_fraction':p,'cost':cost,'calibration_purchase_rate':cal_rate,'test_purchase_rate':n_buy/len(test),'mean_total_loss':{k:float(np.mean(v)) for k,v in values.items()}})
 return result

def analyze(rows,calibration_resamples=5000,test_resamples=10000,scientific=True):
 from .data import validate_splits
 if not rows:raise ValueError('No evaluation rows')
 validate_splits(rows)
 keys=[(r['source'],r['instance_id']) for r in rows]
 if len(set(keys))!=len(keys):raise ValueError('Duplicate evaluation instance')
 for r in rows:
  if r['split'] not in ('train','calibration','test'):raise ValueError('Invalid evaluation split')
  features(r['i0'])
  if not np.isfinite(r['target']) or r['target']<0:raise ValueError('Invalid target')
  for a in r['arms'].values():
   if any(not np.isfinite(a[k]) or a[k]<0 for k in ['loss','none_loss','evsi','tolerance']):raise ValueError('Invalid finite arm statistics')
 out={'sources':{},'primary_family':'4 contrasts across retail/stw, two-sided 98.75%; synthetic sources descriptive','evaluation':'NOT_EVALUATED' if not scientific else 'EVALUATED'}
 for source in sorted({r['source'] for r in rows}):
  splits={s:[r for r in rows if r['source']==source and r['split']==s] for s in ['train','calibration','test']}
  if not all(splits.values()):raise ValueError(f'{source}: incomplete split')
  train,cal,test=(splits[s] for s in ['train','calibration','test']);gates,const,mix=train_selectors(train,cal,calibration_resamples);L=policy_losses(test,gates,const,mix);S=float(np.mean([r['arms']['P']['none_loss'] for r in train]));products=[r['stock_code'] for r in test];counts={s:len({r['stock_code'] for r in rr}) for s,rr in splits.items()};descriptive=source.startswith('synthetic') or counts['test']<100 or counts['calibration']<80 or S<=1e-6 or not scientific
  contrasts={}
  for name,x,threshold in [('benefit_vs_constant',L['main']-L['constant'],-.03),('noninferiority_vs_P',L['main']-L['P'],.02)]:
   ci=np.quantile(cluster_bootstrap(x,products,test_resamples),[.00625,.99375]);eff=float(x.mean()/S) if S>1e-6 else None;interval=(ci/S).tolist() if S>1e-6 else None
   criterion=bool((eff<=-.03 and interval[1]<0) if name.startswith('benefit') else interval[1]<.02) if eff is not None else False
   contrasts[name]={'absolute_mean':float(x.mean()),'effect_training_S':eff,'ci_98_75_training_S':interval,'criterion_met':criterion if not descriptive else None,'descriptive':descriptive}
  sourceout={'products':counts,'n_windows':{s:len(rr) for s,rr in splits.items()},'S_train':S,'constant':const,'calibration_N_mixture':mix,'test_main_switch_rate':float(np.mean([gates['main'].choose(r['i0'])=='N' for r in test])),'test_support_fallback':sum(not gates['main'].supported(features(r['i0'])) for r in test),'gate_models':{k:g.export() for k,g in gates.items()},'contrasts':contrasts,'descriptive':descriptive,'loss_distributions':{k:{'mean':float(x.mean()),'median':float(np.median(x)),'cvar_0_9':cvar(x),'cvar_ci_95':cvar_interval(x,products,test_resamples)} for k,x in L.items()},'cost_curves':cost_curves(test,cal,gates,S)}
  sourceout['numerical_rank_uncertainty']={}
  for belief in ['P','N']:
   diagnostics=[r['diagnostics'][belief] for r in test if 'diagnostics' in r];n_diag=len(diagnostics);n_uncertain=sum(not d['rank_certified'] for d in diagnostics);sourceout['numerical_rank_uncertainty'][belief]={'n_recorded':n_diag,'n_ambiguous':n_uncertain,'fraction_ambiguous':n_uncertain/n_diag if n_diag else None}
  sourceout['loss_distributions']['uniform']=mixture_distribution(L['P'],L['N'],mix,products,test_resamples)
  sourceout['win_tie_loss_fractions']={k:{'better':float(np.mean(L['main']<L[k])),'same':float(np.mean(L['main']==L[k])),'worse':float(np.mean(L['main']>L[k]))} for k in ['P','constant']}
  sourceout['calendar_groups']={}
  for start in sorted({r['start_week'] for r in test}):
   ix=np.array([r['start_week']==start for r in test]);diff=float((L['main']-L['P'])[ix].mean());sourceout['calendar_groups'][str(start)]={'n':int(ix.sum()),'absolute_main_minus_P':diff,'normalized_training_S':diff/S if S>1e-6 else None}
  # Future eligibility is an evaluation-only tag, never a gate input.
  for label,mask in [('target_over_200',[r['target']>200 for r in test]),('legacy_eligible',[r.get('legacy_eligible',False) for r in test])]:
   sourceout[label]={}
   for flag in [False,True]:
    ix=np.array([v==flag for v in mask]);diff=float((L['main']-L['P'])[ix].mean()) if ix.any() else None;unavoidable=np.array([4*max(r['target']-200,0) for r in test]);sourceout[label][str(flag)]={'n':int(ix.sum()),'main_minus_P_absolute':diff,'main_minus_P_fixed_training_S':diff/S if diff is not None and S>1e-6 else None,'main_avoidable_mean':float((L['main']-unavoidable)[ix].mean()) if ix.any() else None,'P_avoidable_mean':float((L['P']-unavoidable)[ix].mean()) if ix.any() else None,'avoidable_mean_difference':diff}
  out['sources'][source]=sourceout
 real=[out['sources'].get(s) for s in ['retail','stw']]
 if scientific and all(real) and not any(s['descriptive'] for s in real):
  out['joint_I1_success']=bool(all(s['contrasts']['noninferiority_vs_P']['criterion_met'] for s in real) and any(s['contrasts']['benefit_vs_constant']['criterion_met'] and s['test_main_switch_rate']>=.1 for s in real))
 else:out['joint_I1_success']=None
 return out
