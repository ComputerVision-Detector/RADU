"""Manifest only; transfer can stream tar without an extra server-side archive."""
import hashlib,json,pathlib
ROOT=pathlib.Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    data=json.loads((ROOT/'comparison-data.js').read_text().removeprefix('window.RADU_REPORT=').rstrip(';\n'))
    paths={c[k] for c in data['cases']+data['formula'] for k in ['crop','page']};external={p:sha(ROOT/p) for p in paths if p.startswith('../')}
    files={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['bundle-manifest.json','local-verification.json']}
    manifest=dict(files=files,external_assets=external,archive_omits_base_and_adapter_weights=True,asset_reference_count=len(paths),
        new_file_bytes=sum((ROOT/n).stat().st_size for n in files),note='External assets are reused unchanged from adjacent experiment folders; verify locally or transfer missing referenced files.')
    (ROOT/'bundle-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in manifest.items() if k not in ['files','external_assets']}))
if __name__=='__main__':main()
