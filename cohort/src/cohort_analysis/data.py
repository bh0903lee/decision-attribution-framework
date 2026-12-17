"""Prospective cohorts from raw records; stdlib XLSX/CSV parser, no processed data."""
import csv, datetime as dt, hashlib, zipfile, posixpath
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
PREFIX='a16-eswa-upgrade-v1'
CALENDARS={'retail':{'train':{0,16},'calibration':{32,48},'test':{64,80}},'stw':{'train':{0},'calibration':{16},'test':{32}}}
CAPS={'train':400,'calibration':240,'test':240}
NON_PRODUCT={'POST','D','M','C2','DOT','BANK CHARGES','S','AMAZONFEE','ADJUST','ADJUST2','PADS','TEST001','TEST002','CRUK','B','gift_0001_10','gift_0001_20','gift_0001_30','gift_0001_40','gift_0001_50','SP1002','DCGSSBOY','DCGSSGIRL'}

def product_hash(source,code):return int(hashlib.sha256(f'{PREFIX}|{source}|{code}'.encode('utf-8')).hexdigest()[:8],16)
def product_split(source,code):return ('train','train','calibration','test')[product_hash(source,code)%4]
def eligible(i0,min_active=4):
 a=np.asarray(i0)
 if a.shape!=(6,):raise ValueError('Eligibility sees exactly six initial counts')
 return bool(np.count_nonzero(a>0)>=min_active and a.max()<=200)

def windows(series,source,nweeks,min_active=4):
 """Series keys originate from raw past-or-future sales; eligibility itself excludes future-only SKUs."""
 rows=[]
 for code,observed in sorted(series.items()):
  q=[int(observed.get(w,0)) for w in range(nweeks)]
  for start in range(0,nweeks-15,16):
   chunk=q[start:start+16]
   if not eligible(chunk[:6],min_active):continue
   role=product_split(source,str(code))
   # Keep prospective windows even if not in a role's calendar; mark unused explicitly.
   split=role if start in CALENDARS[source][role] else 'unused'
   rows.append({'source':source,'stock_code':str(code),'instance_id':f'{code}:{start}','start_week':start,'split':split,'weeks':chunk})
 return rows

def sampled_splits(rows):
 out=[]
 for source in sorted({r['source'] for r in rows}):
  for split,limit in CAPS.items():
   sub=[r for r in rows if r['source']==source and r['split']==split];codes=sorted({r['stock_code'] for r in sub},key=lambda c:(product_hash(source,c),c))[:limit];keep=set(codes)
   out.extend(r for r in sub if r['stock_code'] in keep)
 validate_splits(out);return out

def validate_splits(rows):
 for source in {r['source'] for r in rows}:
  sets={s:{r['stock_code'] for r in rows if r['source']==source and r['split']==s} for s in CAPS}
  if any(sets[a]&sets[b] for a,b in [('train','calibration'),('train','test'),('calibration','test')]):raise ValueError('Product leakage')
  test_times=[r['start_week']+5 for r in rows if r['source']==source and r['split']=='test']
  historical=[r['start_week']+15 for r in rows if r['source']==source and r['split'] in ('train','calibration')]
  if test_times and historical and max(historical)>=min(test_times):raise ValueError('Temporal leakage')

def parse_stw(path,min_active=4):
 with Path(path).open(newline='') as f:
  reader=csv.DictReader(f);headers=reader.fieldnames
  if not headers or any(f'W{w}' not in headers for w in range(52)):raise ValueError('Missing STW count columns')
  series={}
  for row in reader:
   code=row[headers[0]]
   if code in series:raise ValueError('Duplicate STW product')
   values=[int(row[f'W{w}']) for w in range(52)]
   if min(values)<0:raise ValueError('Negative STW count')
   series[code]={w:q for w,q in enumerate(values)}
 return windows(series,'stw',52,min_active)

NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def xlsx_rows(path):
 """Yield (sheet_index,row_values), supporting shared strings, inline strings and serial dates."""
 with zipfile.ZipFile(path) as z:
  strings=[]
  if 'xl/sharedStrings.xml' in z.namelist():
   with z.open('xl/sharedStrings.xml') as f:
    for event,e in ET.iterparse(f,events=('end',)):
     if e.tag.endswith('}si'):strings.append(''.join(t.text or '' for t in e.iter() if t.tag.endswith('}t')));e.clear()
  workbook=ET.fromstring(z.read('xl/workbook.xml'));rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'));lookup={e.attrib['Id']:e.attrib['Target'] for e in rels}
  for si,sheet in enumerate(workbook.find('s:sheets',NS)):
   target=lookup[sheet.attrib['{'+NS['r']+'}id']];member=target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target)
   with z.open(member) as f:
    for event,e in ET.iterparse(f,events=('end',)):
     if not e.tag.endswith('}row'):continue
     vals={}
     for c in e:
      if not c.tag.endswith('}c'):continue
      letters=''.join(x for x in c.attrib.get('r','') if x.isalpha());col=0
      for letter in letters:col=26*col+ord(letter.upper())-64
      v=c.find('s:v',NS);typ=c.attrib.get('t');value=v.text if v is not None else None
      if typ=='s' and value is not None:value=strings[int(value)]
      elif typ=='inlineStr':value=''.join(t.text or '' for t in c.iter() if t.tag.endswith('}t'))
      elif value is not None and typ not in ('str','d'):
       n=float(value);value=int(n) if n.is_integer() else n
      vals[col-1]=value
     yield si,[vals.get(j) for j in range(max(vals,default=-1)+1)]
     e.clear()

def parse_retail(path,nweeks=106,min_active=4):
 weekly=defaultdict(lambda:defaultdict(int));headers={};origin=dt.date(2009,11,30);cut=dt.datetime(2010,12,10)
 for si,row in xlsx_rows(path):
  if si not in headers:
   headers[si]={str(v).lower().replace(' ',''):i for i,v in enumerate(row)};continue
  h=headers[si]
  def get(*names):
   for name in names:
    if name in h:return row[h[name]] if h[name]<len(row) else None
   raise ValueError(f'Missing required column {names}')
  inv,code,qty,when=get('invoice','invoiceno'),get('stockcode'),get('quantity'),get('invoicedate')
  if qty is None or float(qty)<=0 or when is None or str(inv).startswith('C'):continue
  if isinstance(when,(int,float)):when=dt.datetime(1899,12,30)+dt.timedelta(days=when)
  elif isinstance(when,str):when=dt.datetime.fromisoformat(when)
  if si>0 and when<cut:continue
  code=str(code).strip()
  if code in NON_PRODUCT or not code[:1].isdigit():continue
  week=(when.date()-origin).days//7
  if week<0 or week>=nweeks:raise ValueError(f'Transaction outside fixed calendar: {week}')
  weekly[code][week]+=int(qty)
 return windows(weekly,'retail',nweeks,min_active)

def drift_slope():
 lo,hi=0.,10.;t=np.arange(6)
 while hi-lo>1e-12:
  b=(lo+hi)/2;z=np.exp(b*t);z/=z.mean()
  if np.mean((z-1)**2)>1/6:hi=b
  else:lo=b
 return (lo+hi)/2

def synthetic(smoke=False,seed=None):
 seed=(2026101401 if smoke else 2026101404) if seed is None else seed
 counts={'train':4,'calibration':2,'test':2} if smoke else {'train':400,'calibration':240,'test':240}
 b=drift_slope();rows=[]
 for env,(mu,kind) in enumerate([(20,'noise'),(20,'drift'),(60,'noise'),(60,'drift')]):
  source=f'synthetic_{mu}_{kind}';lam=mu*np.exp(b*np.arange(6));lam/=np.exp(b*np.arange(6)).mean()
  for sn,(split,n) in enumerate(counts.items()):
   for unit in range(n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,env,sn,unit,0]));initial=rng.negative_binomial(5,5/(5+mu),6) if kind=='noise' else rng.poisson(lam)
    # Separate streams guarantee target/candidates do not depend on policy or feature implementation.
    future=[int(np.random.default_rng(np.random.SeedSequence([seed,env,sn,unit,j+1])).poisson(mu)) for j in range(10)]
    code=f'{source}_{split}_{unit}';rows.append({'source':source,'stock_code':code,'instance_id':code+':0','start_week':{'train':0,'calibration':16,'test':32}[split],'split':split,'weeks':initial.astype(int).tolist()+future})
 return rows
