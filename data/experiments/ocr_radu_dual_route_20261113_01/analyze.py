"""Post-selection paired OCR, earlier router comparison and math-containing plain text."""
import collections,importlib.util,json,pathlib,re,time
import numpy as np
from rapidfuzz.distance import Levenshtein
from prepare import ROOT,REPO,OLD,MIX,read,save,lines
def previous_helpers():
    s=importlib.util.spec_from_file_location('prior_posthoc',OLD/'analyze.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.ROOT=ROOT;return m
def main():
    t=time.perf_counter();helper=previous_helpers();pages={p['id']:p for p in read(MIX/'page-audit.json')['pages']};quality={};comparison={};math={}
    for phase in ['validation','test']:
        quality[phase]=helper.quality(phase,pages);current=lines(ROOT/(phase+'-case-results.jsonl'));previous={r['key']:r for r in lines(OLD/(phase+'-case-results.jsonl'))};out=[]
        for r in current:
            old=previous[r['key']];assert r['reference']==old['reference'] and r['crop_sha256']==old['crop_sha256'] and r['texts']['parent']==old['texts']['parent']
            for label,name in [('previous_router','router'),('previous_diagram','diagram')]:
                text=old['texts'][name];r['texts'][label]=text;ref=helper.norm(r['reference']) if r['reference'] is not None else None
                r['scores'][label]=None if ref is None else dict(errors=Levenshtein.distance(ref,helper.norm(text)),chars=len(ref),exact=ref==helper.norm(text),no_space_errors=Levenshtein.distance(ref.replace(' ',''),helper.norm(text).replace(' ','')))
            out.append(r)
        (ROOT/(phase+'-comparison-cases.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
        comparison[phase]={}
        for scope in ['native','detected']:
            for domain in ['mixed','fc_a','hdbpmn']:
                rs=[r for r in out if r['scope']==scope and r['domain']==domain and r['reference'] is not None]
                if not rs:continue
                den=sum(r['scores']['parent']['chars'] for r in rs);methods={}
                for method in ['parent','previous_router','previous_diagram','diagram','router']:
                    error=sum(r['scores'][method]['errors'] for r in rs);methods[method]=dict(errors=error,chars=den,cer=error/den if den else None,exact=sum(r['scores'][method]['exact'] for r in rs))
                comparison[phase][scope+'|'+domain]=dict(valid=len(rs),inputs=sum(r['scope']==scope and r['domain']==domain for r in out),methods=methods)
        # Regex strata are a diagnostic, not runtime language/formula labels or new GT.
        selected=[r for r in out if r['scope']=='native' and r['domain']=='fc_a' and re.search(r'sqrt|[/^=<>]',r['reference'])]
        for name,rs in [('math_or_code_plain_text',selected),('i_zero',[r for r in out if r['scope']=='native' and r['domain']=='fc_a' and r['reference'] and re.search(r'\bi\s*=\s*0\b',r['reference'])]),('until_in_time',[r for r in out if r['scope']=='native' and r['domain']=='fc_a' and r['reference'] and 'until in time' in r['reference'].lower()])]:
            den=sum(r['scores']['parent']['chars'] for r in rs);math[phase+'|'+name]=dict(cases=len(rs),chars=den,ids=[r['key'] for r in rs],methods={})
            for method in ['parent','previous_router','diagram','router']:
                error=sum(r['scores'][method]['errors'] for r in rs);math[phase+'|'+name]['methods'][method]=dict(errors=error,cer=error/den if den else None,exact=sum(r['scores'][method]['exact'] for r in rs))
    save('paired-analysis.json',quality);save('comparison-analysis.json',comparison);save('timing-analysis.json',helper.latency());save('math-plain-text-analysis.json',math)
    save('analysis-verification.json',dict(independent_DP_scores=sum(v['independent_DP_scores'] for v in quality.values()),previous_parent_reference_and_crop_match=True,LaTeX_structure_accuracy=None,selection_changed=False,seconds=time.perf_counter()-t))
    print(json.dumps(read(ROOT/'analysis-verification.json')))
if __name__=='__main__':main()
