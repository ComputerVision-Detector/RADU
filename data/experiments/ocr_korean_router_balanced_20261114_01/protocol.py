import collections,math,re
STRATA=('korean','english_text','math_code')
SYMBOL_CODE=r'sqrt|[=<>^+*/%{}\[\]_|\\×÷≤≥≠≈∑∫√πΔδ−-]|\b(?:if|else|while|for|return|int|float|bool|true|false)\b'
def korean_label(text):return int(bool(re.search('[가-힣ㄱ-ㅎㅏ-ㅣ\u1100-\u11ff]',text)))
def stratum(text):
    if not isinstance(text,str):raise ValueError('transcription required')
    if korean_label(text):return 'korean'
    if re.search(SYMBOL_CODE,text,re.I) or not re.search('[A-Za-z]',text):return 'math_code'
    return 'english_text'
def example_weight(row,old_score,old_threshold):
    if row.get('phase')!='train' or not isinstance(row.get('text'),str):raise ValueError('labeled train only')
    if not math.isfinite(old_score):raise ValueError('finite training score required')
    label=korean_label(row['text'])
    return label,3. if label and (old_score<=.2 or len(row['text'])<=8) else 4. if not label and old_score>=old_threshold else 1.
def balance_weights(groups,hardness):
    if len(groups)!=len(hardness) or set(groups)!=set(STRATA) or any(not math.isfinite(x) or x<=0 for x in hardness):raise ValueError('three nonempty strata with positive finite weights required')
    counts=collections.Counter(groups);totals={g:sum(h for x,h in zip(groups,hardness) if x==g) for g in STRATA};negative=counts['english_text']+counts['math_code']
    weights=[h/(totals[g]/counts[g])*(1. if g=='korean' else negative/(2*counts[g])) for g,h in zip(groups,hardness)]
    return weights,negative/counts['korean']
def protect(old,score,threshold):
    if old not in ['parent','diagram']:raise ValueError('unknown expert')
    if threshold is None:return old
    return 'parent' if old=='parent' or score is None or score>=threshold else 'diagram'
def retained_gain(p,c,n):return (p-n)/(p-c) if p>c else None
def pick(candidates):
    if not candidates:raise ValueError('no validation candidates')
    eligible=[c for c in candidates if c['eligible']];balanced=[c for c in candidates if c['korean_ok'] and c['english_ok']];korean=[c for c in candidates if c['korean_ok']]
    return min(eligible or balanced or korean or candidates,key=lambda c:(c['escaped'],c['math_false_protection'],c['false_protection'],c['rank'],c['protected']))
