"""Manifest-scoped training and fail-closed validation selection."""
def public_training(rows,manifests):
    pages={m['id'] for m in manifests if m['split']=='train'};selected=[]
    for r in rows:
        if r['domain']=='mixed':continue
        if r['domain'] not in ['fc_a','hdbpmn'] or r['page_id'] not in pages:raise ValueError('OCR training row outside approved manifest train')
        if not isinstance(r.get('text'),str) or not r['text'].strip():raise ValueError('native OCR transcription required; never structure completion')
        selected.append(r)
    return selected
def domain_weights(counts):
    if set(counts)!=set(['fc_a','hdbpmn']) or min(counts.values())<=0:raise ValueError('both public domains required')
    n=sum(counts.values());return {d:n*.5/count for d,count in counts.items()}
def select_combination(candidates,baseline=None):
    eligible=[c for c in candidates if c['eligible']]
    if eligible:return dict(min(eligible,key=lambda c:(c['rank'],c['diagram_choices'],c['epoch'])),adopt=True)
    diagnostic=min(candidates,key=lambda c:(c['rank'],c['epoch']))
    return dict(diagnostic,adopt=False,policy=dict(diagnostic['policy'],enabled=False),metrics=baseline or {},diagram_choices=0,
        diagnostic_candidate=diagnostic,reason='no combination passed validation; parent-only fallback')
