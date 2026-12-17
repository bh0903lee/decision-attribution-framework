import sys,unittest,tempfile,json,subprocess,os,csv
from pathlib import Path
import numpy as np
from scipy.stats import poisson
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from cohort_analysis import data,model,policy
from cohort_analysis.__main__ import checked_config

class BayesianTests(unittest.TestCase):
 def test_six_point_posterior_oracle(self):
  p=model.PolicyPair([1,3,6,2,4,5],False);theta,prior=model.grid(np.log(4.5),False)
  # Mean is 3.5; exact 6 points, including four points legacy model omits.
  lw=np.log(prior)+sum(poisson.logpmf(y,model.core.inventory_rate(theta,t,0)) for y,t in zip([1,3,6,2,4,5],model.TIMES));expected=np.exp(lw-logsumexp(lw))
  np.testing.assert_allclose(p.beliefs['P']['w'],expected,rtol=1e-12)
  other=model.PolicyPair([1,7,1,8,1,5],False);self.assertFalse(np.allclose(p.beliefs['P']['w'],other.beliefs['P']['w']))
 def test_terminal_loss_poisson_for_both(self):
  p=model.PolicyPair([2,3,2,4,3,2],False);lam=model.core.inventory_rate(p.theta,1,0)
  for g in [0,13,26]:
   y=np.arange(1000);loss=np.array([np.sum(poisson.pmf(y,lam[g])*(4*np.maximum(y-q,0)+np.maximum(q-y,0))) for q in [0,4,200]])
   np.testing.assert_allclose(p.loss[g,[0,4,200]],loss,atol=1e-9)
 def test_omitted_bound_and_rank(self):
  p=model.PolicyPair([2,3,2,4,3,2],False);b=p.beliefs['P'];lam=model.core.inventory_rate(p.theta,.1,0)
  def risk(h):
   mass=model.core.count_pmf_matrix(np.arange(h+1),lam,None);return np.min((b['w'][:,None]*mass).T@p.loss,axis=1).sum()
  diff=risk(200)-risk(3);self.assertGreaterEqual(diff,-1e-10);self.assertLessEqual(diff,p.tail_bound('P',0,3)+1e-9)
  self.assertTrue(model.select_design([1,3],[.01,.01],10)['rank_certified'])
  uncertain=model.select_design([1,1.1],[.2,.2],10);self.assertFalse(uncertain['rank_certified']);self.assertEqual(uncertain['index'],1)
 def test_grid_cap_failure_not_silent(self):
  with self.assertRaises(model.NumericalFailure):model.PolicyPair([20]*6,False,outcome_cap=1).score()
 def test_no_unobserved_data_in_actions(self):
  r=data.synthetic(True)[0];a=model.evaluate_record(r,False);j=a['arms']['P']['design_index'];changed={**r,'weeks':list(r['weeks'])};changed['weeks'][15]+=900
  for k in range(9):
   if k!=j:changed['weeks'][6+k]+=1000
  b=model.evaluate_record(changed,False);self.assertEqual(a['arms']['P']['action'],b['arms']['P']['action']);self.assertEqual(j,b['arms']['P']['design_index'])
 def test_price_monotonic_and_equality(self):
  p=model.PolicyPair([3]*6,False);p.score();d=p.designs['P'];self.assertFalse(p.purchase('P',d['evsi']));v=[p.purchase('P',x) for x in [0,.1,1,1000]];self.assertEqual(v,sorted(v,reverse=True))
 def test_overflow_loss_identity(self):
  self.assertEqual(model.actual_loss(150,999),3396);self.assertEqual(model.avoidable_loss(150,999),200)

class DataTests(unittest.TestCase):
 def test_eligibility_prospective_overflow_and_zeros(self):
  s={'100':{w:3 for w in range(6)},'200':{w:3 for w in range(6,16)}};s['100'][15]=999
  rows=data.windows(s,'retail',16);self.assertEqual(len(rows),1);self.assertEqual(rows[0]['weeks'][15],999);self.assertEqual(rows[0]['weeks'][6],0)
  with self.assertRaises(ValueError):data.eligible([3]*15)
 def test_hash_and_time_split(self):
  series={str(i):{w:2 for w in range(96)} for i in range(400)};rows=data.sampled_splits(data.windows(series,'retail',96));data.validate_splits(rows)
  for r in rows:self.assertIn(r['start_week'],data.CALENDARS['retail'][r['split']])
  for role in ['train','calibration','test']:self.assertTrue(any(r['split']==role for r in rows))
 def test_stw_raw_parser_keeps_future_cap_and_ignores_normalized(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'data.csv'
   with p.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['Product_Code']+[f'W{x}' for x in range(52)]+['Normalized0']);q=[3]*52;q[15]=999;w.writerow(['a']+q+['NAN'])
   rows=data.parse_stw(p);self.assertEqual(len(rows),3);self.assertEqual(rows[0]['weeks'][15],999)
 def test_one_active_parser_sensitivity(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'data.csv'
   with p.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['Product_Code']+[f'W{x}' for x in range(52)]);q=[0]*52;q[0]=3;q[15]=999;w.writerow(['a']+q)
   self.assertEqual(data.parse_stw(p),[]);self.assertEqual(len(data.parse_stw(p,min_active=1)),1)
 def test_drift_exact_moments(self):
  b=data.drift_slope();mu=20.;lam=mu*np.exp(b*np.arange(6));lam/=np.exp(b*np.arange(6)).mean();self.assertAlmostEqual(lam.mean(),mu,places=11);self.assertAlmostEqual(np.var(lam,ddof=1),mu**2/5,places=8)
 def test_synthetic_count_streams_and_splits(self):
  a=data.synthetic(True);b=data.synthetic(True);self.assertEqual(a,b);self.assertEqual(len(a),32);self.assertEqual(len({r['stock_code'] for r in a}),32);self.assertEqual({len(r['weeks']) for r in a},{16})
  self.assertTrue(all(r['weeks'][i]>=0 for r in a for i in range(16)))

def fixture(split,n=24,delta=-2):
 rows=[]
 for i in range(n):
  x=2 if i%2==0 else 10;rows.append({'source':'fixture','stock_code':f'{split}{i}','instance_id':f'{split}{i}:0','start_week':{'train':0,'calibration':16,'test':32}[split],'split':split,'i0':[x]*6,'target':5,'arms':{b:{'loss':10+(delta if b=='N' else 0),'none_loss':12,'evsi':3,'evsi_lower':3,'tolerance':1e-8,'avoidable_loss':10+(delta if b=='N' else 0)} for b in ['P','N']}})
 return rows

class PolicyTests(unittest.TestCase):
 def test_gate_supported_fallback_and_calibration(self):
  train=fixture('train',48);cal=fixture('calibration',48);g=policy.Gate(train,cal,resamples=80)
  self.assertEqual(g.choose([2]*6),'N');self.assertEqual(g.choose([100]*6),'P')
  sparse=policy.Gate(train,fixture('calibration',10),resamples=80);self.assertEqual(sparse.choose([2]*6),'P')
  bad=policy.Gate(train,fixture('calibration',48,delta=2),resamples=80);self.assertEqual(bad.choose([2]*6),'P')
 def test_cluster_bootstrap_variable_windows(self):
  # All samples from one cluster retain its within-product windows, not independent rows.
  v=policy.cluster_bootstrap([1,3,8],['a','a','b'],100,8);self.assertTrue(set(v).issubset({2.,4.,8.}))
 def test_fractional_cvar(self):self.assertAlmostEqual(policy.cvar(range(11)),(10+.1*9)/1.1)
 def test_analysis_paths_and_no_smoke_evaluation(self):
  rows=fixture('train',48)+fixture('calibration',48)+fixture('test',12);r=policy.analyze(rows,32,32,False);s=r['sources']['fixture'];self.assertEqual(r['evaluation'],'NOT_EVALUATED');self.assertIsNone(r['joint_I1_success']);self.assertIn('cvar_ci_95',s['loss_distributions']['main']);self.assertIn('calendar_groups',s);self.assertEqual(len(s['cost_curves']),18)
 def test_price_curve_matches_hand_cost(self):
  train,cal,test=fixture('train',48),fixture('calibration',48),fixture('test',4);g,c,m=policy.train_selectors(train,cal,32);curves=policy.cost_curves(test,cal,g,100)
  for row in curves:
   expected=10 if row['policy']=='P' else 8
   self.assertEqual(row['mean_total_loss']['always'],expected+row['cost']);self.assertEqual(row['mean_total_loss']['never'],12)
 def test_config_integrity(self):
  c=checked_config(ROOT/'configs/smoke.json');self.assertFalse(c['production_grid'])
  with self.assertRaises(ValueError):checked_config(ROOT/'configs/smoke.json','0'*64)
 def test_explicit_mode_no_default_launch(self):
  env={**os.environ,'PYTHONPATH':str(ROOT/'src')};p=subprocess.run([sys.executable,'-m','cohort_analysis'],env=env,capture_output=True,text=True);self.assertNotEqual(p.returncode,0);self.assertIn('--mode',p.stderr)
if __name__=='__main__':unittest.main()
