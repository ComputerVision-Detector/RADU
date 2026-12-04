"""Bind image-only runtime jobs and code before expert inference."""
import collections,hashlib,json,pathlib,re
from prepare import ROOT,REPO,MIX,read,save,sha
def main():
    assert not (ROOT/'benchmark-load.json').exists(),'cannot revise after test start'
    source=read(ROOT/'source-lock.json');manifest=read(MIX/'bundle-manifest.json');binding=read(ROOT/'binding.json')
    for folder,key in [(pathlib.Path(binding['parent_adapter']),'parent_sha256'),(pathlib.Path(binding['selected_adapter']),'selected_adapter_sha256')]:
        assert sha(folder/'adapter_model.safetensors')==binding[key]
        for f in folder.iterdir():
            if f.is_file():
                if folder==pathlib.Path(binding['selected_adapter']):assert sha(f)==manifest[str(f.relative_to(MIX))]
                source[str(f)]=sha(f)
    save('source-lock.json',source)
    allrows={p:read(ROOT/(p+'-rows.json')) for p in ['validation','test']}
    for phase,rows in allrows.items():
        (ROOT/(phase+'-runtime-jobs.jsonl')).write_text(''.join(json.dumps(dict(id=r['key'],image=r['image'],crop_sha256=r['crop_sha256']))+'\n' for r in rows))
    groups=collections.defaultdict(list)
    for r in allrows['test']:
        if r['scope']=='detected':groups[r['page_id']].append(r)
    ordered=[]
    for page,rs in sorted(groups.items(),key=lambda x:hashlib.sha256(x[0].encode()).hexdigest()):
        ordered.append(dict(page_id=page,domain=rs[0]['domain'],jobs=[dict(id=r['key'],image=r['image'],crop_sha256=r['crop_sha256']) for r in rs]))
    save('test-detected-groups.json',ordered)
    formulas=[];counts={}
    for phase,rs in allrows.items():
        rs=[r for r in rs if r['scope']=='native'];seen=set();selected=[]
        def add(pool,kind,n):
            added=0
            for r in sorted(pool,key=lambda r:hashlib.sha256(('formula-v1|'+r['key']).encode()).hexdigest()):
                if r['key'] not in seen:selected.append(dict(r,formula_stratum=kind));seen.add(r['key']);added+=1
                if added>=n:break
        add([r for r in rs if r['domain']=='fc_a' and re.search(r'sqrt|[/^]',r['reference'])],'root_fraction_candidate',6)
        add([r for r in rs if r['domain']=='fc_a' and re.search('[=<>]',r['reference'])],'operator_code_candidate',6)
        add([r for r in rs if r['domain']=='mixed' and re.search(r'[=<>^]',r['reference'])],'mixed_candidate',6)
        add([r for r in rs if r['domain']=='fc_a' and re.fullmatch(r'[A-Za-z ]+',r['reference'])],'plain_text_control',6)
        formulas+=selected;counts[phase]=dict(collections.Counter(r['formula_stratum'] for r in selected))
    save('formula-cases.json',formulas)
    (ROOT/'formula-jobs.jsonl').write_text(''.join(json.dumps(dict(id=r['key'],image=r['image'],crop_sha256=r['crop_sha256']))+'\n' for r in formulas))
    save('formula-protocol.json',dict(counts=counts,base_without_LoRA=True,OCR_cap=128,formula_cap=512,selection_uses_GT_for_candidate_strata_only=True,
        no_formula_structure_GT=True,not_in_main_router=True,notes='plain publisher transcription cannot certify LaTeX semantic or structural accuracy'))
    names=['PLAN.md','router.py','worker.py','prepare.py','fit.py','evaluate.py','test_router.py','test_evaluate.py','classifier.json','binding.json','source-lock.json',
        'train-rows.json','validation-rows.json','test-rows.json','validation-cache.json','test-cache.json','validation-scores.json',
        'validation-runtime-jobs.jsonl','test-runtime-jobs.jsonl','test-detected-groups.json','formula-cases.json','formula-jobs.jsonl','formula-protocol.json','validation-missing-jobs.jsonl','test-missing-jobs.jsonl']
    save('exec-lock.json',{n:sha(ROOT/n) for n in names});print('Bound',len(names),'files; detector pages',len(ordered),'formula cases',len(formulas))
if __name__=='__main__':main()
