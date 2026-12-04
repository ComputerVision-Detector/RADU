"""Fit source-proxy image classifier on train only; export portable NumPy inference."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import hashlib,json,pathlib,time,warnings,re
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from router import features,probability,VERSION
ROOT=pathlib.Path(__file__).resolve().parent
def main():
    t=time.perf_counter();rows=json.load(open(ROOT/'train-rows.json'));xs=[];labels=[]
    for r in rows:
        xs.append(features(np.array(Image.open(r['image']).convert('RGB'))));labels.append(int(r['domain'] in ['fc_a','hdbpmn']))
    x=np.stack(xs);y=np.array(labels);scaler=StandardScaler();z=scaler.fit_transform(x)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always');model=LogisticRegression(C=1.,class_weight='balanced',max_iter=500,random_state=42,solver='lbfgs').fit(z,y)
    assert not any(issubclass(w.category,ConvergenceWarning) for w in ws),'classifier did not converge'
    artifact=dict(version=VERSION,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
        label='training-source proxy: diagram(fc_a/hdbpmn)=1, existing handwritten notes(mixed)=0; not language or optimal-expert truth',
        trained_rows=len(rows),optimizer='sklearn LogisticRegression lbfgs C1 balanced',iterations=model.n_iter_.tolist())
    # Shape features only for Hangul presence: drop explicit color/raw pixel-size summary.
    hi=list(range(880));hx=x[:,hi];hy=np.array([int(bool(re.search('[가-힣ᄀ-ᇿㄱ-ㅣ]',r['text']))) for r in rows]);hs=StandardScaler();hz=hs.fit_transform(hx)
    with warnings.catch_warnings(record=True) as hws:
        warnings.simplefilter('always');hm=LogisticRegression(C=1.,class_weight='balanced',max_iter=500,random_state=42,solver='lbfgs').fit(hz,hy)
    assert not any(issubclass(w.category,ConvergenceWarning) for w in hws)
    artifact['hangul_head']=dict(feature_indices=hi,mean=hs.mean_.tolist(),scale=hs.scale_.tolist(),coef=hm.coef_[0].tolist(),intercept=float(hm.intercept_[0]),
        label='train GT Hangul presence proxy; runtime sees pixels only',iterations=hm.n_iter_.tolist())
    indices=np.linspace(0,len(x)-1,100,dtype=int);expected=model.predict_proba(z[indices])[:,1];actual=np.array([probability(x[i],artifact) for i in indices])
    assert np.max(np.abs(expected-actual))<1e-5,(expected[:3],actual[:3])
    (ROOT/'classifier.json').write_text(json.dumps(artifact,indent=2)+'\n')
    val=json.load(open(ROOT/'validation-rows.json'));scores=[];v0=time.perf_counter()
    for r in val:
        im=Image.open(r['image']).convert('RGB');rgb=np.array(im);score=probability(features(rgb),artifact)
        scores.append(dict(key=r['key'],score=score,hangul_score=probability(features(rgb),artifact['hangul_head']),aspect=im.width/im.height))
    (ROOT/'validation-scores.json').write_text(json.dumps(scores,indent=2)+'\n')
    receipt=dict(train_rows=len(x),features=x.shape[1],source_proxy_train_accuracy=float((model.predict(z)==y).mean()),
        exported_max_probability_error=float(np.max(np.abs(expected-actual))),fit_and_feature_seconds=v0-t,validation_feature_seconds=time.perf_counter()-v0,
        validation_not_used_for_fit=True,LoRA_optimizer_steps=0,hangul_head_train_positive=int(hy.sum()),hangul_head_train_accuracy=float((hm.predict(hz)==hy).mean()),versions=dict(numpy=np.__version__,sklearn=__import__('sklearn').__version__))
    (ROOT/'fit-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
