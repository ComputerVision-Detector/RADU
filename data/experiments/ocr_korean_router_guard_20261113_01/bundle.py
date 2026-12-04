import hashlib,json,pathlib
from common import ROOT,REPO,save
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    d=json.loads((ROOT/'comparison-data.js').read_text().removeprefix('window.RADU_REPORT=').rstrip(';\n'));refs={r[k] for r in d['cases'] for k in ['crop','page']}
    external={r:sha(REPO/'data/experiments'/r.removeprefix('../')) for r in refs if r.startswith('../')}
    files={str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['bundle-manifest.json','local-verification.json']}
    save('bundle-manifest.json',dict(files=files,external_assets=external,new_bytes=sum((ROOT/n).stat().st_size for n in files),weights='new classifier only; original OCR weights stay immutable on workstation'))
    print(json.dumps(dict(files=len(files),external_assets=len(external),new_bytes=sum((ROOT/n).stat().st_size for n in files))))
if __name__=='__main__':main()
