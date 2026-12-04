"""Apply only approved optional hooks; preserve exact preexisting dirty source files."""
import difflib,json,pathlib,shutil
from prepare import ROOT,REPO,HOOKS,read,save,sha
def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError('source hook differs from reviewed starting code')
    return text.replace(old,new,1)
def main():
    assert (ROOT/'test-evaluation.json').exists() and (ROOT/'cold-runtime.json').exists()
    before=read(ROOT/'hook-before.json')
    for n,h in before.items():assert sha(REPO/n)==h,('shared source changed during experiment',n)
    updates={n:(REPO/n).read_text() for n in HOOKS}
    n='src/cv/ocr_engine.py';updates[n]=replace_once(updates[n],"    if key == \"paddleocrvl16lora\":", "    if key == \"paddleocrvl16routed\":\n        from src.cv.ocr_dual_route import recognize_routed\n        return recognize_routed(image, device)\n    if key == \"paddleocrvl16lora\":")
    n='src/web/backend/app.py';updates[n]=replace_once(updates[n],'"paddleocrvl16lora", "clova"','"paddleocrvl16lora", "paddleocrvl16routed", "clova"')
    assert updates[n].count('engine == "paddleocrvl16lora"')==3
    updates[n]=updates[n].replace('engine == "paddleocrvl16lora"','engine in {"paddleocrvl16lora", "paddleocrvl16routed"}')
    n='src/web/frontend/index.html';updates[n]=replace_once(updates[n],'<option value="paddleocrvl16lora">PaddleOCR-VL 1.6 + LoRA (GPU)</option>','<option value="paddleocrvl16lora">PaddleOCR-VL 1.6 + LoRA (GPU)</option><option value="paddleocrvl16routed">한국어·영문 도식 라우팅 · 실험용 (GPU)</option>')
    n='src/web/frontend/app.js';updates[n]=replace_once(updates[n],'e.source === "paddleocrvl16lora" ? "미제공"','["paddleocrvl16lora", "paddleocrvl16routed"].includes(e.source) ? "미제공"')
    patches=[];installed={}
    for name in ['ocr_dual_route.py','ocr_dual_route_worker.py']:
        target=REPO/'src/cv'/name
        if target.exists():raise FileExistsError(target)
    for n,text in updates.items():
        patches.extend(difflib.unified_diff((REPO/n).read_text().splitlines(True),text.splitlines(True),fromfile='before/'+n,tofile='after/'+n))
    for name in ['ocr_dual_route.py','ocr_dual_route_worker.py']:
        target=REPO/'src/cv'/name;shutil.copyfile(ROOT/'integration'/name,target);installed[str(target)]=sha(target)
    for n,text in updates.items():
        target=REPO/n;temp=target.with_name(target.name+'.dual-route-tmp');temp.write_text(text);temp.replace(target)
        copy=ROOT/'source-after'/n;copy.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(target,copy);installed[str(target)]=sha(target)
    (ROOT/'integration.patch').write_text(''.join(patches))
    selected=read(ROOT/'selection.json')['chosen'];binding=read(ROOT/'binding.json')
    names=['binding.json','policy.json','classifier.json','worker.py','router.py','exec-lock.json','selection-lock.json']
    save('deployment.json',dict(engine='paddleocrvl16routed',selected_epoch=selected['epoch'],validation_qualified=selected['adopt'],policy_enabled=selected['policy'].get('enabled',True),
        files={n:sha(ROOT/n) for n in names},installed_files=installed,parent_sha256=binding['parent_sha256'],candidate_sha256=binding['selected_adapter_sha256'],
        scope='public-only continuation from mixed parent; plain text OCR on approved RADU manifest; no extra formula sources'))
    print(json.dumps(dict(installed_files=len(installed),existing_hooks=len(HOOKS),default_changed=False,validation_qualified=selected['adopt'])))
if __name__=='__main__':main()
