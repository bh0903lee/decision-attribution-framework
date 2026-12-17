"""Explicit smoke/scientific modes with config and core integrity checks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,hashlib,json,platform,time,resource,signal
from multiprocessing import Pool, TimeoutError as PoolTimeout
from pathlib import Path
import numpy as np, scipy
from .model import ROOT,evaluate_record,PolicyPair
from .data import synthetic,parse_retail,parse_stw,sampled_splits
from .policy import analyze,Gate

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def checked_config(path,expected=None):
 config=json.loads(Path(path).read_text());actual=sha(path)
 if expected is not None and actual!=expected:raise ValueError('Config hash mismatch')
 if config['core_sha256']!=sha(ROOT/'frozen_core/design_core.py'):raise ValueError('Core hash mismatch')
 if config.get('eligibility_min_active',4) not in (1,4):raise ValueError('Only the 4/6 primary or the 1/6 descriptive eligibility is supported')
 if config.get('schema')!=1 or config.get('workers') not in range(1,5):raise ValueError('Invalid config')
 return config

def work(args):
 rec,production=args;r=evaluate_record(rec,production);w=rec['weeks'];r['legacy_eligible']=bool(sum(x>0 for x in w[:15])>=12 and max(w[:15])<=200 and w[15]<=200);return r

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['smoke','scientific'],required=True);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--expected-config-sha256');ap.add_argument('--dataset',choices=['synthetic','retail','stw','both-real'],default='synthetic');ap.add_argument('--retail-raw',type=Path);ap.add_argument('--stw-raw',type=Path);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
 if args.mode=='scientific' and not args.expected_config_sha256:ap.error('Scientific mode requires an explicit expected config hash for reproducibility')
 c=checked_config(args.config,args.expected_config_sha256)
 if args.mode=='smoke' and args.dataset!='synthetic':ap.error('Smoke uses synthetic/raw-schema fixtures only; real full-file evaluation is scientific mode')
 if args.mode=='scientific' and (not c['production_grid'] or c['calibration_resamples']!=5000 or c['test_resamples']!=10000):ap.error('Scientific mode requires the production grid and the configured bootstrap counts')
 args.out.mkdir(parents=True,exist_ok=False);start=time.monotonic();meta={'mode':args.mode,'dataset':args.dataset,'config_sha256':sha(args.config),'core_sha256':sha(ROOT/'frozen_core/design_core.py'),'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'production_grid':args.mode=='scientific','scientific_run':args.mode=='scientific','eligibility_min_active':c.get('eligibility_min_active',4),'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'src').rglob('*.py'))}}
 dump(args.out/'provenance.json',meta)
 try:
  def alarm_handler(signum,frame):raise TimeoutError('Configured total wall budget exceeded; no scientific result')
  signal.signal(signal.SIGALRM,alarm_handler);signal.setitimer(signal.ITIMER_REAL,max(.001,c['wall_seconds']))
  if args.mode=='smoke' or args.dataset=='synthetic':records=synthetic(smoke=args.mode=='smoke')
  else:
   records=[]
   if args.dataset in ('retail','both-real'):
    if args.retail_raw is None:raise ValueError('--retail-raw required')
    records+=parse_retail(args.retail_raw,min_active=c.get('eligibility_min_active',4));meta['retail_raw_sha256']=sha(args.retail_raw)
   if args.dataset in ('stw','both-real'):
    if args.stw_raw is None:raise ValueError('--stw-raw required')
    records+=parse_stw(args.stw_raw,min_active=c.get('eligibility_min_active',4));meta['stw_raw_sha256']=sha(args.stw_raw)
   records=sampled_splits(records)
  rows=[]
  with Pool(processes=c['workers']) as pool:
   stream=pool.imap(work,((r,args.mode=='scientific') for r in records),chunksize=1)
   for _ in records:
    remaining=c['wall_seconds']-(time.monotonic()-start)
    if remaining<=0:raise TimeoutError('Configured wall budget exceeded; no scientific result')
    try:r=stream.next(timeout=remaining)
    except PoolTimeout:raise TimeoutError('Configured wall budget exceeded; no scientific result')
    rows.append(r)
    if args.mode=='scientific':
     with (args.out/'rows.partial.jsonl').open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
  if args.mode=='smoke':
   # Exercise gate/analysis paths, but do not emit simulated effect ranks or evaluated contrasts.
   result=analyze(rows,calibration_resamples=64,test_resamples=64,scientific=False)
   production=PolicyPair([3,4,5,4,6,5],production=True);prod_scores=production.score()
   summary={'status':'PASS','evaluation':'NOT_EVALUATED','n_smoke_instances':len(rows),'smoke_state_count':27,'production_fixture_state_count':len(production.theta),'production_fixture_scores_finite':all(np.isfinite(d['risks']).all() for d in prod_scores.values()),'analysis_sources_exercised':len(result['sources']),'all_actions_legal':all(0<=r['arms'][b]['action']<=200 for r in rows for b in ['P','N']),'all_risks_finite':all(np.isfinite(d['risks']).all() for r in rows for d in r['diagnostics'].values()),'all_bounds_pass':all(max(d['risk_bounds'])<=d['epsilon'] for r in rows for d in r['diagnostics'].values()),'grid_note':'32-instance smoke uses 27 states; a separate 1053-state production-grid fixture is also scored. No full scientific effect analysis.'}
   dump(args.out/'smoke_summary.json',summary)
  else:
   analysis=analyze(rows,c['calibration_resamples'],c['test_resamples'],c.get('eligibility_min_active',4)==4);analysis['analysis_role']='primary_eligibility' if c.get('eligibility_min_active',4)==4 else 'descriptive_eligibility_sensitivity';dump(args.out/'analysis.json',analysis);summary={'status':'COMPLETE','scientific_run':True,'n':len(rows)}
  signal.setitimer(signal.ITIMER_REAL,0)
  meta['elapsed_seconds']=time.monotonic()-start;meta['parent_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;meta['children_peak_rss_kib']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss;dump(args.out/'provenance.json',meta);print(json.dumps(summary,ensure_ascii=False))
 except Exception as error:
  signal.setitimer(signal.ITIMER_REAL,0)
  dump(args.out/'failure.json',{'status':'FAILED','error_type':type(error).__name__,'message':str(error),'evaluation':'NOT_EVALUATED','elapsed_seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
