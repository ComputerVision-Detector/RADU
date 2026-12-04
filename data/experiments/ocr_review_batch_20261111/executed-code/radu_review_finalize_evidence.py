import json,inspect,platform,subprocess,hashlib,shutil
from pathlib import Path
from src.ocr_data.audit import sha256
r=Path('data/experiments/ocr_review_batch_20261111');plan=json.load(open(r/'batch/plan.json'));items=[json.load(open(p)) for p in sorted((r/'batch/inference').glob('*.json'))];cmp=json.load(open(r/'batch/comparisons.json'));rows=[]
for c in dict.fromkeys(m['condition'] for m in plan['matrix']):
 pairs=[x for x in cmp if x['condition']==c];rows.append(dict(condition=c,targets=len(pairs),changed_texts=sum(x['text_changed'] for x in pairs),same_target_unpadded_inputs=sum(x['unpadded_inputs_equal'] for x in pairs),same_first_logits=sum(x['first_logits_equal'] for x in pairs)))
repeats=[]
for target in plan['targets']:
 d={x['condition']:x for x in items if x['target']==target}
 for a,b in [('original297','original297_repeat'),('single','single_repeat')]:
  repeats.append(dict(target=target,condition=a,token_ids_equal=d[a]['token_ids']==d[b]['token_ids'],all_score_receipts_equal=d[a]['scores']==d[b]['scores'],input_tensors_equal=d[a]['input_tensors']==d[b]['input_tensors']))
assert all(x['token_ids_equal'] and x['all_score_receipts_equal'] and x['input_tensors_equal'] for x in repeats)
historical=[dict(target=x['target'],condition=x['condition'],equal=x['text']==plan['historical'][x['target']][x['condition']]) for x in items if x['condition'] in ['original297','compact244']]
assert all(x['equal'] for x in historical)
summary=dict(conditions=rows,same_context_repeats=repeats,historical_cache_matches=historical,conv2=[dict(condition=x['condition'],text=x['text']) for x in items if x['target']==plan['conv2']],inference_inputs=dict(matrix=330,probe_v1_incorrect_whole_batch_hook=8,probe_v2_target_slice=8,probe_v3_attention_localization=8,probe_v4_MLP_localization=8,contract_smoke=2,total=364),note='probe v1 whole-batch hidden shapes incomparable; superseded by target-sliced probes v2-v4; no accuracy/threshold selection')
with (r/'batch/summary.json').open('x') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
import torch,transformers,peft
from transformers import AutoProcessor,GenerationConfig
proc=AutoProcessor.from_pretrained('models/vision_language/PaddleOCR-VL-1.6',local_files_only=True)
classes=[type(proc),type(proc.image_processor),type(proc.tokenizer)]
files={inspect.getfile(c) for c in classes};probe=json.load(open(r/'batch/probe-v4/probe-result.json'));files|={x['file'] for x in probe['module_implementation'].values()}
env=dict(python=platform.python_version(),platform=platform.platform(),torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),processor_classes=[c.__name__ for c in classes],implementation_files_sha256={p:sha256(p) for p in files},generation_defaults=GenerationConfig.from_pretrained('models/vision_language/PaddleOCR-VL-1.6',local_files_only=True).to_dict(),tokenizer=dict(padding_side='left for inference',eos_token_id=proc.tokenizer.eos_token_id,pad_token_id=proc.tokenizer.pad_token_id),actual_model_implementation='Transformers installed PaddleOCRVL implementation (not the local legacy modeling_paddleocr_vl.py)',gpu=subprocess.check_output(['nvidia-smi'],text=True))
with (r/'environment.json').open('x') as f:json.dump(env,f,ensure_ascii=False,indent=2)
print(rows);print('evidence recorded')
