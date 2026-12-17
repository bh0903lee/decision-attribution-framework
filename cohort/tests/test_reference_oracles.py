"""Reference oracles built independently of the implementation; synthetic fixtures only."""
import unittest, sys, math, tempfile, csv, json, hashlib, zipfile, datetime as dt, subprocess, os, time
from xml.sax.saxutils import escape
from pathlib import Path
import numpy as np
from scipy.stats import poisson, nbinom
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cohort_analysis import model, data, policy


def enumerated_terminal(theta, high=1500):
    lam=np.exp(theta[:,0]+theta[:,1])
    d=np.arange(high+1);q=np.arange(201)
    loss=4*np.maximum(d[:,None]-q,0)+np.maximum(q-d[:,None],0)
    return poisson.pmf(d[None,:],lam[:,None])@loss

class IndependentModelOracles(unittest.TestCase):
    def test_six_point_posterior_and_poisson_terminal_direct_enumeration(self):
        i0=np.array([3,7,2,9,5,4]);p=model.PolicyPair(i0,production=False)
        theta=p.theta;center=np.log(i0.mean()+1)
        prior=np.exp(-.5*((theta[:,0]-center)/.35)**2-.5*(theta[:,1]/.4)**2-.5*(theta[:,2]/.6)**2);prior/=prior.sum()
        times=np.array([-.5,-.4,-.3,-.2,-.1,0.])
        means=np.exp(theta[:,0,None]+theta[:,1,None]*times+theta[:,2,None]*np.sin(2*np.pi*times))
        terminal=enumerated_terminal(theta)
        np.testing.assert_allclose(p.loss,terminal,rtol=1e-10,atol=1e-10)
        for name in ['P','N']:
            ll=(poisson.logpmf(i0,means) if name=='P' else nbinom.logpmf(i0,10,10/(10+means))).sum(1)
            lw=np.log(prior)+ll;want=np.exp(lw-logsumexp(lw))
            np.testing.assert_allclose(p.beliefs[name]['w'],want,rtol=1e-12,atol=1e-13)
            self.assertEqual(p.action(name),int(np.argmin(want@terminal)))
        altered=model.PolicyPair([3,9,5,2,7,4],production=False)
        self.assertFalse(np.allclose(p.beliefs['P']['w'],altered.beliefs['P']['w']))

    def test_truncation_bounds_against_full_count_enumeration(self):
        p=model.PolicyPair([2,3,2,4,2,3],production=False)
        for name in ['P','N']:
            w=p.beliefs[name]['w'];theta=p.theta
            for j in [0,4,8]:
                t=(j+1)/10;lam=np.exp(theta[:,0]+theta[:,1]*t+theta[:,2]*np.sin(2*np.pi*t));y=np.arange(1201)
                mass=poisson.pmf(y[None,:],lam[:,None]) if name=='P' else nbinom.pmf(y[None,:],10,10/(10+lam[:,None]))
                by_y=np.min((w[:,None]*mass).T@p.loss,axis=1)
                for h in [0,5,20]:
                    actual=by_y[h+1:].sum();bound=p.tail_bound(name,j,h)
                    self.assertGreaterEqual(bound+1e-11,actual)
                    want=np.dot(w*p.loss.max(1),mass[:,h+1:].sum(1))
                    self.assertAlmostEqual(bound,want,places=9)
        score=p.score()
        self.assertEqual(score['P']['outcome_high'],score['N']['outcome_high'])
        for name in ['P','N']:
            self.assertTrue(all(b<=score[name]['epsilon'] for b in score[name]['risk_bounds']))

    def test_numerical_cap_failure_is_not_silent_row_exclusion(self):
        p=model.PolicyPair([2]*6,production=False,outcome_cap=0)
        with self.assertRaises(model.NumericalFailure):p.score()

    def test_rank_intervals_and_latest_ambiguous_design(self):
        x=model.select_design([1,2,3],[.1,.1,.1],10)
        self.assertTrue(x['rank_certified']);self.assertEqual(x['index'],0)
        x=model.select_design([1,1.08,4],[.2,.01,.1],10)
        self.assertFalse(x['rank_certified']);self.assertEqual(x['ambiguity_candidates'],[0,1]);self.assertEqual(x['index'],1)
        x=model.select_design([2,2,2],[0,0,0],10)
        self.assertFalse(x['rank_certified']);self.assertEqual(x['index'],2)

    def test_target_and_unselected_measurement_mutations(self):
        rec={'source':'retail','stock_code':'fixture','instance_id':'fixture:0','start_week':0,'split':'test','weeks':[2,3,2,4,2,3]+[3]*9+[6]}
        a=model.evaluate_record(rec,production=False)
        changed={**rec,'weeks':list(rec['weeks'])};changed['weeks'][15]=1000
        b=model.evaluate_record(changed,production=False)
        self.assertEqual(a['diagnostics'],b['diagnostics'])
        for name in ['P','N']:
            self.assertEqual(a['arms'][name]['action'],b['arms'][name]['action'])
            unchosen=next(j for j in range(9) if j!=a['arms'][name]['design_index'])
            changed={**rec,'weeks':list(rec['weeks'])};changed['weeks'][6+unchosen]=9999
            c=model.evaluate_record(changed,production=False)
            self.assertEqual(a['arms'][name]['action'],c['arms'][name]['action'])
            self.assertEqual(a['diagnostics'][name],c['diagnostics'][name])
        self.assertEqual(model.actual_loss(180,250),280.)
        self.assertEqual(model.avoidable_loss(180,250),80.)

    def test_zero_value_and_price_monotonicity_without_posthoc_outcomes(self):
        p=model.PolicyPair([2]*6,production=False)
        p.designs={'P':{'evsi':0.,'evsi_interval':[0.,0.],'tolerance':1e-8}}
        self.assertFalse(p.purchase('P',0));self.assertFalse(p.purchase('P',1))
        p.designs={'P':{'evsi':2.,'evsi_interval':[1.9,2.],'tolerance':1e-8}}
        self.assertEqual([p.purchase('P',c) for c in [0,1,2,3]],[True,True,False,False])
        self.assertFalse(p.purchase('P',2-1e-9))


class IndependentDataOracles(unittest.TestCase):
    def test_hash_split_calendars_and_future_only_exclusion(self):
        codes=[str(10000+i) for i in range(100)]
        series={c:{w:5 for w in range(106)} for c in codes}
        series['future_only']={95:999}
        rows=data.windows(series,'retail',106)
        self.assertFalse(any(r['stock_code']=='future_only' for r in rows))
        sub=data.sampled_splits(rows)
        self.assertEqual(hashlib.sha256(data.PREFIX.encode()).hexdigest(),'7e237feca2bad4b3b265c0c4f04e5645b878e677cb019073cd0e6c832ddaae70')  # split salt unchanged
        for r in sub:
            n=int(hashlib.sha256((data.PREFIX+'|retail|'+r['stock_code']).encode()).hexdigest()[:8],16)%4
            role=['train','train','calibration','test'][n]
            self.assertEqual(r['split'],role)
            self.assertIn(r['start_week'],{'train':[0,16],'calibration':[32,48],'test':[64,80]}[role])
        self.assertEqual(sorted(r['instance_id'] for r in sub),sorted(r['instance_id'] for r in data.sampled_splits(rows[::-1])))
        roles={k:{r['stock_code'] for r in sub if r['split']==k} for k in ['train','calibration','test']}
        self.assertFalse(roles['train']&roles['test'] or roles['calibration']&roles['test'] or roles['train']&roles['calibration'])
        self.assertLess(max(r['start_week']+15 for r in sub if r['split']!='test'),min(r['start_week']+5 for r in sub if r['split']=='test'))
        bad=[{'source':'retail','stock_code':'x','start_week':0,'split':'train'},{'source':'retail','stock_code':'x','start_week':64,'split':'test'}]
        with self.assertRaises(ValueError):data.validate_splits(bad)

    def test_stw_raw_columns_future_target_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'raw.csv';heads=['Product_Code']+[f'W{i}' for i in range(52)]+['Normalized 0']
            x=[4]*6+[0]*9+[999]+[0]*36
            with path.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(heads);w.writerow(['P1']+x+[777]);w.writerow(['P2']+[0]*15+[999]+[0]*36+[999])
            rows=data.parse_stw(path)
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['weeks'],x[:16]);self.assertEqual(rows[0]['weeks'][15],999)
            x[6:16]=[100000]*10
            with path.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(heads);w.writerow(['P1']+x+[777])
            altered=data.parse_stw(path)
            self.assertEqual(rows[0]['instance_id'],altered[0]['instance_id']);self.assertEqual(rows[0]['split'],altered[0]['split'])

    def test_xlsx_real_schema_overlap_cancellations_and_missing_future(self):
        # Build an OOXML workbook independently of the parser, with shared strings and serial dates.
        ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
        strings=['Invoice','StockCode','Description','Quantity','InvoiceDate','Price','Customer ID','Country','10001','10002','POST','C123']
        origin=dt.datetime(2009,11,30);epoch=dt.datetime(1899,12,30)
        def serial(w,days=0):return (origin+dt.timedelta(weeks=w,days=days)-epoch).days
        def row(vals,index):
            cells=[]
            for j,v in enumerate(vals):
                if v is None:continue
                ref=chr(65+j)+str(index)
                if isinstance(v,str):
                    if v not in strings:strings.append(v)
                    cells.append(f'<c r="{ref}" t="s"><v>{strings.index(v)}</v></c>')
                else:cells.append(f'<c r="{ref}"><v>{v}</v></c>')
            return '<row>'+''.join(cells)+'</row>'
        headers=strings[:8]
        rows1=[headers]+[[123,'10001','item',7,serial(w),1,123,'UK'] for w in range(48,54)]
        rows1 += [['C123','10001','item',900,serial(48),1,123,'UK'],[123,'POST','post',900,serial(48),1,123,'UK'],[123,'10002','future',999,serial(63),1,123,'UK'],[123,'10001','item',-4,serial(49),1,123,'UK'],[123,'10001','item',999,serial(63),1,123,'UK']]
        rows2=[headers,[123,'10001','item',100,serial(52,2),1,123,'UK'],[123,'10001','item',3,serial(53,4),1,123,'UK']]
        sheets=['<worksheet xmlns="'+ns+'"><sheetData>'+''.join(row(x,i+1) for i,x in enumerate(rows))+'</sheetData></worksheet>' for rows in [rows1,rows2]]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'raw.xlsx'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('xl/workbook.xml','<workbook xmlns="'+ns+'" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="2009" r:id="rId1"/><sheet name="2010" r:id="rId2"/></sheets></workbook>')
                z.writestr('xl/_rels/workbook.xml.rels','<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Target="/xl/worksheets/sheet2.xml"/></Relationships>')
                z.writestr('xl/sharedStrings.xml','<sst xmlns="'+ns+'">'+''.join('<si><t>'+escape(x)+'</t></si>' for x in strings)+'</sst>')
                for i,x in enumerate(sheets):z.writestr(f'xl/worksheets/sheet{i+1}.xml',x)
            rows=data.parse_retail(path)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['start_week'],48)
        self.assertEqual(rows[0]['weeks'],[7,7,7,7,7,10]+[0]*9+[999])

    def test_one_active_week_sensitivity_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sensitivity.csv'
            with path.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['Product_Code']+[f'W{i}' for i in range(52)])
                w.writerow(['P1']+[5]+[0]*51)
            self.assertEqual(data.parse_stw(path),[])
            rows=data.parse_stw(path,min_active=1)
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['weeks'],[5]+[0]*15)

    def test_synthetic_theoretical_matching_and_split_streams(self):
        b=data.drift_slope();z=np.exp(b*np.arange(6));z/=z.mean()
        for mu in [20,60]:
            lam=mu*z
            self.assertAlmostEqual(lam.mean(),mu,places=10)
            self.assertAlmostEqual(mu+np.var(lam,ddof=1),mu+mu*mu/5,places=7)
        rows=data.synthetic(smoke=True)
        self.assertEqual(len(rows),32);self.assertEqual(len({r['stock_code'] for r in rows}),32)
        self.assertEqual(rows,data.synthetic(smoke=True))
        self.assertTrue(all(len(r['weeks'])==16 for r in rows))


def policy_row(code,i0,p,n,split='calibration',source='fixture',none=10,evsi=2):
    return {'source':source,'stock_code':code,'instance_id':code+':0','start_week':{'train':0,'calibration':16,'test':32}[split],'split':split,'i0':list(i0),'target':5,'legacy_eligible':False,'arms':{k:{'loss':v,'none_loss':none,'avoidable_loss':v,'evsi':evsi,'evsi_lower':evsi,'tolerance':1e-8} for k,v in [('P',p),('N',n)]}}

class IndependentPolicyOracles(unittest.TestCase):
    def training(self):
        return [policy_row('train'+str(i),x,10,9,split='train') for i,x in enumerate([[1]*6,[10]*6,[1,10]*3,[10,1]*3])]
    def test_invalid_initial_counts_are_rejected_by_policy_features(self):
        for invalid in [[1,2,3,4,5,float('nan')],[1,2,3,4,5,-1],[1,2,3,4,5,.5],[1]*5]:
            with self.assertRaises(ValueError):policy.features(invalid)
            with self.assertRaises(ValueError):model.PolicyPair(invalid,production=False)

    def test_gate_unique_products_boundaries_and_negative_upper(self):
        train=self.training();cal=[policy_row('c'+str(i),[2]*6,10,9) for i in range(20)]
        g=policy.Gate(train,cal,resamples=100)
        self.assertEqual(g.choose([2]*6),'N');self.assertEqual(g.choose([20]*6),'P')
        self.assertEqual(g.cell(g.cuts),0)
        sparse=policy.Gate(train,[policy_row('one',[2]*6,10,9) for i in range(30)],resamples=100)
        self.assertEqual(sparse.choose([2]*6),'P')
        tied=policy.Gate(train,[policy_row('c'+str(i),[2]*6,10,10) for i in range(20)],resamples=100)
        self.assertEqual(tied.choose([2]*6),'P')
        self.assertEqual(g.export()['cells'][0]['upper_99_375'],-1.)
    def test_cluster_resampling_is_product_cluster_with_window_weighting(self):
        samples=policy.cluster_bootstrap([0.,10.,10.],['A','B','B'],resamples=500,seed=123)
        self.assertEqual(set(np.round(samples,8)),{0.,round(20/3,8),10.})
    def test_exact_loss_mixture_and_cost_calibration_rate(self):
        train=self.training();cal=[policy_row('c'+str(i),[2]*6,10,9) for i in range(20)]
        gates,const,mix=policy.train_selectors(train,cal,resamples=100)
        test=[policy_row('t0',[2]*6,20,4,split='test'),policy_row('t1',[2]*6,4,20,split='test')]
        loss=policy.policy_losses(test,gates,const,.25)
        np.testing.assert_allclose(loss['uniform'],[16.,8.])
        # A 50% calibration purchase rate is frozen; test targets do not choose this rate.
        cal=[policy_row('c1',[2]*6,5,5,evsi=2),policy_row('c2',[2]*6,5,5,evsi=0)]
        test=[policy_row('t0',[2]*6,4,4,split='test',none=10,evsi=2),policy_row('t1',[2]*6,8,8,split='test',none=10,evsi=0)]
        curves=policy.cost_curves(test,cal,gates,20)
        r=next(r for r in curves if r['policy']=='P' and r['price_fraction']==.05)
        self.assertEqual(r['calibration_purchase_rate'],.5);self.assertEqual(r['test_purchase_rate'],.5)
        self.assertEqual(r['mean_total_loss'],{'never':10.,'always':7.,'selective':7.5,'uniform_purchase':8.5})
    def test_cvar_fractional_tail_oracle(self):
        x=[0.]*9+[10.,100.]
        self.assertAlmostEqual(policy.cvar(x),(100+.1*10)/1.1,places=10)
    def test_randomized_mixture_tail_not_tail_of_expected_losses(self):
        p=np.array([0.,0.]);n=np.array([100.,100.])
        self.assertAlmostEqual(policy.mixture_tail(p,n,.05),50.)
        self.assertAlmostEqual(policy.mixture_tail(p,n,0.),0.)
        self.assertAlmostEqual(policy.mixture_tail(p,n,1.),100.)
        r=policy.mixture_distribution(p,n,.05,['a','b'],32)
        self.assertAlmostEqual(r['mean'],5.);self.assertAlmostEqual(r['cvar_0_9'],50.)
        self.assertEqual(r['cvar_ci_95'],[50.,50.])
    def test_analysis_rejects_duplicate_product_and_time_leakage(self):
        import copy
        rows=self.training()+[policy_row('cal'+str(i),[2]*6,10,9) for i in range(20)]+[policy_row('test',[2]*6,10,9,split='test')]
        with self.assertRaisesRegex(ValueError,'Duplicate'):policy.analyze(rows+[rows[-1]],32,32,False)
        bad=copy.deepcopy(rows);bad[-1]['stock_code']=bad[0]['stock_code']
        with self.assertRaisesRegex(ValueError,'Product leakage'):policy.analyze(bad,32,32,False)
        bad=copy.deepcopy(rows);bad[-1]['start_week']=0
        with self.assertRaisesRegex(ValueError,'Temporal leakage'):policy.analyze(bad,32,32,False)
        bad=copy.deepcopy(rows);bad[-1]['arms']['P']['loss']=float('nan')
        with self.assertRaisesRegex(ValueError,'finite'):policy.analyze(bad,32,32,False)

    def test_primary_family_manual_constants_and_eval_only_strata(self):
        rows=[]
        for source in ['retail','stw']:
            rows += [{**r,'source':source} for r in self.training()]
            rows += [policy_row(source+'lo'+str(i),[2]*6,10,5,source=source) for i in range(40)]
            rows += [policy_row(source+'hi'+str(i),[8]*6,10,20,source=source) for i in range(40)]
            rows += [policy_row(source+'t'+str(i),[2]*6,10,5,split='test',source=source) for i in range(100)]
        for i,r in enumerate(rows):
            if r['split']=='test':r['diagnostics']={'P':{'rank_certified':i%2==0},'N':{'rank_certified':True}}
        result=policy.analyze(rows,calibration_resamples=16,test_resamples=16,scientific=True)
        self.assertTrue(result['joint_I1_success'])
        for source in ['retail','stw']:
            r=result['sources'][source]
            self.assertEqual(r['constant'],'P');self.assertEqual(r['S_train'],10.)
            self.assertEqual(r['numerical_rank_uncertainty']['P']['fraction_ambiguous'],.5)
            self.assertEqual(r['numerical_rank_uncertainty']['N']['fraction_ambiguous'],0.)
            self.assertEqual(r['contrasts']['benefit_vs_constant']['effect_training_S'],-.5)
            self.assertEqual(r['contrasts']['benefit_vs_constant']['ci_98_75_training_S'],[-.5,-.5])
            self.assertTrue(r['contrasts']['noninferiority_vs_P']['criterion_met'])
            self.assertEqual(r['legacy_eligible']['False']['main_minus_P_fixed_training_S'],-.5)
            self.assertEqual(r['legacy_eligible']['False']['avoidable_mean_difference'],-5.)
            self.assertEqual(r['loss_distributions']['main']['cvar_ci_95'],[5.,5.])
            self.assertEqual(r['calendar_groups']['32']['absolute_main_minus_P'],-5.)
        altered=[{**r,'legacy_eligible':True} if r['split']=='test' else r for r in rows]
        changed=policy.analyze(altered,calibration_resamples=16,test_resamples=16,scientific=True)
        for source in ['retail','stw']:
            self.assertEqual(result['sources'][source]['gate_models'],changed['sources'][source]['gate_models'])
            self.assertEqual(result['sources'][source]['contrasts'],changed['sources'][source]['contrasts'])

    def test_descriptive_small_samples_never_claim_joint_success(self):
        rows=[]
        for source in ['retail','stw']:
            rows += [{**r,'source':source} for r in self.training()]
            rows += [policy_row(source+'c'+str(i),[2]*6,10,9,source=source) for i in range(20)]
            rows += [policy_row(source+'t'+str(i),[2]*6,10,1,split='test',source=source) for i in range(3)]
        result=policy.analyze(rows,calibration_resamples=32,test_resamples=32,scientific=True)
        self.assertIsNone(result['joint_I1_success'])
        for source in ['retail','stw']:
            self.assertTrue(result['sources'][source]['descriptive'])
            self.assertIsNone(result['sources'][source]['contrasts']['benefit_vs_constant']['criterion_met'])


class IndependentCLIOracles(unittest.TestCase):
    def test_config_integrity_and_worker_budget_failure(self):
        from cohort_analysis.__main__ import checked_config
        c=json.loads((ROOT/'configs/smoke.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'config.json';path.write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError,'Config hash'):checked_config(path,'0'*64)
            broken={**c,'core_sha256':'0'*64};path.write_text(json.dumps(broken))
            with self.assertRaisesRegex(ValueError,'Core hash'):checked_config(path)
            c['wall_seconds']=.0001;path.write_text(json.dumps(c))
            env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            started=time.monotonic();run=subprocess.run([sys.executable,'-m','cohort_analysis','--mode','smoke','--config',str(path),'--out',str(Path(tmp)/'out')],env=env,capture_output=True,text=True,timeout=8)
            self.assertNotEqual(run.returncode,0);self.assertLess(time.monotonic()-started,8)
            report=json.loads((Path(tmp)/'out/failure.json').read_text())
            self.assertEqual(report['error_type'],'TimeoutError');self.assertEqual(report['evaluation'],'NOT_EVALUATED')
            self.assertFalse((Path(tmp)/'out/analysis.json').exists())

if __name__=='__main__':unittest.main()



