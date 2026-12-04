import math,re
KOREAN=re.compile('[\u1100-\u11ff\u3131-\u318e\uac00-\ud7a3]')
def korean_label(text):
    if not isinstance(text,str):raise ValueError('transcription string required')
    return int(bool(KOREAN.search(text)))
def training_label(row):
    if row.get('phase')!='train':raise ValueError('train split only')
    return korean_label(row.get('text'))
def protect(old_expert,score,threshold):
    if old_expert not in ['parent','diagram']:raise ValueError('unknown expert')
    if old_expert=='parent' or threshold is None:return old_expert
    if score is None:return 'parent'
    if not math.isfinite(score) or not 0<=score<=1:raise ValueError('invalid Korean score')
    return 'parent' if score>=threshold else 'diagram'
def retained_gain(parent,current,candidate):
    gain=parent-current
    return (parent-candidate)/gain if gain>0 else None
