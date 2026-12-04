"""Freeze this experiment's evidence; never edit model, GT, or product files."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

TASK = Path('/home/data/radu_cv_final_20261114_01')
REPO = Path('/home/user/Desktop/RADU')

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

verification = json.loads((TASK / 'verification.json').read_text())
assert verification['protected_files'] == 29908
assert verification['original_LoRAs_GT_inputs_and_diagnostic_artifacts_unchanged']
assert verification['web_E2E_conditions'] == 4
assert verification['OCR_regions'] == 206
assert verification['health'] == 'ok'

paths = set(json.loads((TASK / 'server-before-hashes.json').read_text()))
paths.update({'configs/ocr_cv_final.lock.json', 'tests/test_cv_final_modes.py',
              'docs/CV_FINAL_HANDOFF_2026-11-14.md'})
for rel in sorted(paths):
    target = TASK / 'server-after' / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / rel, target)
shutil.copyfile(REPO / 'docs/CV_FINAL_HANDOFF_2026-11-14.md',
                TASK / 'CV_FINAL_HANDOFF_2026-11-14.md')
shutil.copyfile(TASK / 'server.log', TASK / 'server-log-final-snapshot.log')

patch = []
for rel in sorted(paths):
    before = TASK / 'server-before' / rel
    after = TASK / 'server-after' / rel
    old = before.read_text().splitlines(keepends=True) if before.exists() else []
    new = after.read_text().splitlines(keepends=True)
    if old != new:
        patch.extend(difflib.unified_diff(old, new,
            fromfile='a/' + rel if before.exists() else '/dev/null',
            tofile='b/' + rel))
(TASK / 'canonical-increment.patch').write_text(''.join(patch))
(TASK / 'server-after-hashes.json').write_text(json.dumps(
    {rel: sha(TASK / 'server-after' / rel) for rel in sorted(paths)},
    ensure_ascii=False, indent=2) + '\n')

excluded = {'server.log', 'evidence-manifest.json', 'local-evidence-receipt.json'}
files = {}
for path in sorted(TASK.rglob('*')):
    rel = str(path.relative_to(TASK))
    if path.is_symlink():
        raise RuntimeError('Unexpected symlink: ' + rel)
    if not path.is_file() or rel in excluded:
        continue
    if '__pycache__' in path.parts or '.pytest_cache' in path.parts:
        continue
    files[rel] = sha(path)
manifest = {'schema_version': 1, 'experiment': TASK.name,
            'excluded_mutable_log': 'server.log',
            'frozen_log': 'server-log-final-snapshot.log', 'files': files}
(TASK / 'evidence-manifest.json').write_text(json.dumps(
    manifest, ensure_ascii=False, indent=2) + '\n')
archive = TASK.parent / (TASK.name + '-evidence.tar.gz')
with tarfile.open(archive, 'w:gz') as bundle:
    for rel in [*files, 'evidence-manifest.json']:
        bundle.add(TASK / rel, arcname=rel, recursive=False)
print(json.dumps({'archive': str(archive), 'sha256': sha(archive),
                  'bytes': archive.stat().st_size,
                  'evidence_files': len(files), 'source_files': len(paths)}))
