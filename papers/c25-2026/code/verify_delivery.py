"""Verify the delivered source/data package. Generated outputs are intentionally excluded."""
from pathlib import Path
import hashlib
import json
import sys

def verify(root, include_notebook=False):
    root=Path(root).resolve()
    manifest=json.loads((root/'MANIFEST_SHA256.json').read_text(encoding='utf-8'))
    failures=[];checked=0
    for name, expected in manifest.items():
        # Colab autosaves execution outputs/metadata. Its notebook snapshot is
        # verified at packaging time, not used as an immutable runtime input.
        if name.endswith('.ipynb') and not include_notebook: continue
        f=(root/name).resolve()
        if not f.is_relative_to(root) or not f.is_file(): failures.append(name+': missing or unsafe path')
        elif hashlib.sha256(f.read_bytes()).hexdigest()!=expected: failures.append(name+': content differs')
        checked+=1
    if failures: raise RuntimeError('Package verification failed:\n'+'\n'.join(failures))
    print(f'[ok] {checked} source/data/document files match the delivery manifest (notebook autosave excluded by default)')
    return checked

if __name__=='__main__':verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
