import math,re
def korean_label(text):return int(bool(re.search('[가-힣ㄱ-ㅎㅏ-ㅣ\u1100-\u11ff]',text)))
def example_weight(row,old_score,old_threshold):
    if row.get('phase')!='train' or not isinstance(row.get('text'),str):raise ValueError('labeled train only')
    label=korean_label(row['text'])
    if not math.isfinite(old_score):raise ValueError('finite training score required')
    return label,3. if label and (old_score<=.2 or len(row['text'])<=8) else 4. if not label and old_score>=old_threshold else 1.
def protect(old,score,threshold):
    if old not in ['parent','diagram']:raise ValueError('unknown expert')
    if threshold is None:return old
    return 'parent' if old=='parent' or score is None or score>=threshold else 'diagram'
def retained_gain(p,c,n):return (p-n)/(p-c) if p>c else None
def pick(candidates):
    if not candidates:raise ValueError('no validation candidates')
    eligible=[c for c in candidates if c['eligible']]
    protected=[c for c in candidates if c['korean_ok']]
    return min(eligible or protected or candidates,key=lambda c:(c['escaped'],c['false_protection'],c['rank'],c['protected']))
