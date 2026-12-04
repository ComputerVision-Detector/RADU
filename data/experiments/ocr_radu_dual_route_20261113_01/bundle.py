"""Portable result manifest; reuse immutable neighboring image artifacts."""
import hashlib,json,pathlib
from prepare import ROOT,REPO,read,save
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    data=json.loads((ROOT/'comparison-data.js').read_text().removeprefix('window.RADU_REPORT=').rstrip(';\n'))
    refs={c[k] for c in data['cases'] for k in ['crop','page']};external={n:sha(REPO/'data/experiments'/n.removeprefix('../')) for n in refs if n.startswith('../')}
    files={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['bundle-manifest.json','local-verification.json']}
    save('bundle-manifest.json',dict(files=files,external_assets=external,new_bytes=sum((ROOT/n).stat().st_size for n in files),base_and_original_training_images_not_copied=True,
        note='Includes actual new adapters and optimizer receipts. Image references reuse adjacent prior experiment assets. Server viewer uses canonical project symlink URL.'))
    print(json.dumps(dict(files=len(files),external_assets=len(external),bytes=sum((ROOT/n).stat().st_size for n in files))))
if __name__=='__main__':main()
