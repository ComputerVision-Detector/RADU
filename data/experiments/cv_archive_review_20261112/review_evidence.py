"""Read-only archive discovery and independent cached CV metric checks; no GPU."""
import hashlib,json,os,re,subprocess,tarfile,unicodedata
from pathlib import Path
from collections import defaultdict
ROOT=Path.cwd();OUT=ROOT/'data/experiments/cv_archive_review_20261112'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,d):
 with (OUT/name).open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def read(p):return json.load(open(p))
def canon(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFC',s)).strip()
def dist(a,b):
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  curr=[i]
  for j,y in enumerate(b,1):curr.append(min(prev[j]+1,curr[j-1]+1,prev[j-1]+int(x!=y)))
  prev=curr
 return prev[-1]
def metrics(rows,predictions):
 ids=[(r['page_id'],r['region_id']) for r in rows];lookup={(r['page_id'],r['region_id']):r['text'] for r in predictions}
 assert len(ids)==len(set(ids)) and len(lookup)==len(predictions) and set(ids)==set(lookup)
 pairs=[(canon(r['text']),canon(lookup[(r['page_id'],r['region_id'])])) for r in rows]
 errors=sum(dist(a,b) for a,b in pairs);units=sum(len(a) for a,b in pairs)
 compact=[(''.join(a.split()),''.join(b.split())) for a,b in pairs];ce=sum(dist(a,b) for a,b in compact);cu=sum(len(a) for a,b in compact)
 return dict(pages=len({r['page_id'] for r in rows}),regions=len(rows),reference_units=units,errors=errors,CER=errors/units,no_space_errors=ce,no_space_units=cu,no_space_CER=ce/cu,exact=sum(a==b for a,b in pairs)/len(rows))
# Inventories reflect discovered paths, not a claim of manual line-by-line review.
cv=[]
for prefix in ['','HybridOCR/','radu-v2-production/']:
 for p in sorted(Path(prefix+'src/cv').glob('*.py')):cv.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
byhash=defaultdict(list)
for r in cv:byhash[r['sha256']].append(r['path'])
branches=[]
refs=subprocess.check_output(['git','for-each-ref','--format=%(refname) %(objectname)','refs/remotes/origin'],text=True).splitlines()
for ref in refs:
 name,head=ref.split();paths=subprocess.check_output(['git','ls-tree','-r','--name-only',name],text=True).splitlines();selected=[p for p in paths if p.startswith('src/cv/') or p.startswith('docs/') and any(s in p.lower() for s in ['ocr','arrow','table','training','validation'])]
 branches.append(dict(ref=name,locally_available_head=head,total_tracked_paths=len(paths),CV_and_related_paths=selected,note='local cached branch tree; remote branch names checked via GitHub connector, no claim every remote file was manually read'))
archives=[]
for p in sorted(ROOT.glob('*.tar.gz')):
 with tarfile.open(p,'r:gz') as archive:
  selected=[];members=archive.getmembers()
  for member in members:
   if member.isfile() and member.name.lower().endswith(('.md','.json')) and any(t in member.name.lower() for t in ['report','summary','manifest']):
    raw=archive.extractfile(member).read();selected.append(dict(path=member.name,bytes=member.size,sha256=hashlib.sha256(raw).hexdigest()))
  archives.append(dict(path=p.name,sha256=sha(p),members=len(members),report_manifest_entries=selected))
reports=[]
for prefix in ['docs','HybridOCR/docs','radu-v2-production/docs','data/experiments/ocr_review_batch_20261111','hybridocr-comparison-site/dist','hybridocr-comparison-site-publish/dist']:
 for p in Path(prefix).rglob('*.md'):
  reports.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
save('inventory.json',dict(scope='CV only after user clarification; textual Qwen finetuning/correction excluded from ranking',cv_modules=cv,CV_content_duplicate_groups=list(byhash.values()),branches=branches,archives=archives,report_paths=reports,reading_limit='Source/data/report paths discovered globally; CV-relevant implementations and principal experiment reports read, binary model weights not interpreted as source and not all non-CV files reviewed'))
checks={};inputs=[]
r=[json.loads(x) for x in Path('data/processed/ocr_v2/pilot-v2/recognition_candidates.test.jsonl').read_text().splitlines()]
for arm in ['before','after']:
 p=Path(f'data/experiments/ocr_v2_vl_lora/final/{arm}.test.predictions.json');checks['first_VL_LoRA_'+arm]=metrics(r,read(p)['predictions']);inputs.append(p)
assert checks['first_VL_LoRA_before']['errors']==951 and checks['first_VL_LoRA_after']['errors']==670
m=read('data/experiments/ocr_page_audit_v1/M.json')
for arm in ['C0','C1']:
 p=Path(f'data/experiments/ocr_page_audit_v1/inference/{arm}.json');checks['paired_crop_'+arm]=metrics(m,read(p)['predictions']);inputs.append(p)
assert checks['paired_crop_C0']['errors']==347 and checks['paired_crop_C1']['errors']==383
rows=read('data/experiments/ocr_page_audit_boundary_v1/validation.before.rows.json')
for arm in ['before','after']:
 p=Path(f'data/experiments/ocr_page_audit_boundary_v1/validation/{arm}.json');checks['trim_validation_'+arm]=metrics(rows,read(p)['predictions']);inputs.append(p)
assert checks['trim_validation_before']['errors']==729 and checks['trim_validation_after']['errors']==769
save('independent-CER-rechecks.json',checks)
selected=['docs/OCR_EXPERIMENTS_SUMMARY_2026-11-10.md','docs/OCR_V2_FINETUNE_RESULTS.md','docs/OCR_V2_VL_LORA_RESULTS.md','docs/OCR_LORA_ROUND2_RESULTS.md','docs/OCR_CLEAN_VISION_RESULTS.md','docs/OCR_PAGE_AUDIT_RESULTS.md','docs/OCR_SCOPE_RECOVERY_RESULTS.md','docs/OCR_BOUNDARY_RESULTS.md','docs/STRUCTURE_RULES_IMPLEMENTED.md','docs/TABLE_ARROW_RULES.md','docs/HYBRIDOCR_VALIDATION.md','HybridOCR/docs/HYBRIDOCR_REGIONS_2026-10-25.md','data/experiments/ocr_review_batch_20261111/REPORT.md','src/evaluation/ocr_v2.py','src/evaluation/ocr_finetune_page.py','src/evaluation/ocr_scope_recovery.py','src/evaluation/ocr_page_audit.py','src/evaluation/ocr_boundary.py','src/evaluation/ocr_batch_contract.py','src/evaluation/ocr_batch_probe.py','src/training/ocr_vl_lora.py']
inputs += [Path(p) for p in selected]+[Path(x['path']) for x in cv]
inputs += [Path('data/processed/ocr_v2/pilot-v2/recognition_candidates.test.jsonl'),Path('data/experiments/ocr_page_audit_v1/M.json'),Path('data/experiments/ocr_page_audit_boundary_v1/validation.before.rows.json'),Path('data/experiments/ocr_v2_vl_lora/train/best-adapter/adapter_model.safetensors')]
save('evidence-lock.json',{str(p):sha(p) for p in inputs})
print(json.dumps(dict(CV_modules=len(cv),unique_CV_modules=len(byhash),remote_branch_names=len(branches),archive_count=len(archives),report_paths=len(reports),metric_checks=checks),ensure_ascii=False))
