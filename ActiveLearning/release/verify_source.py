"""Verify a frozen Git source set without importing any circuit/AL modules.

Git-blob identity is portable. Raw checkout bytes may differ through EOL
conversion; --check-worktree validates their clean-filtered Git identities.
Generate a separate M4 checkout-byte manifest for production preflight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PATHS_FILE = 'ActiveLearning/release/release_files.json'
RELEASE_ID = 'simplified-ideal-al-v1'


def git(*args):
    return subprocess.check_output(['git','-c',f'safe.directory={ROOT.as_posix()}',
                                    '--no-optional-locks',*args],cwd=ROOT)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def representation(ref, name):
    return ':'+name if ref=='INDEX' else ref+':'+name


def inspect(ref, check_worktree=False):
    paths=json.loads(git('show',representation(ref,PATHS_FILE)))
    if not isinstance(paths,list) or not paths or paths!=sorted(set(paths)):
        raise ValueError('Whitelist must be nonempty, sorted and unique')
    rows=[]
    raw_hashes={}
    normalized=[]
    for name in paths:
        rel=PurePosixPath(name)
        if not isinstance(name,str) or rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name:
            raise ValueError('Unsafe release path')
        object_ref=representation(ref,name)
        data=git('show',object_ref)
        oid=git('rev-parse',object_ref).decode().strip()
        rows.append({'path':name,'sha256':sha256(data),'git_blob_oid':oid,'size_bytes':len(data)})
        if check_worktree:
            actual=(ROOT/name).resolve(strict=True)
            if not actual.is_relative_to(ROOT) or not actual.is_file():
                raise ValueError('Source escaped checkout: '+name)
            raw=actual.read_bytes()
            raw_hashes[name]=sha256(raw)
            filtered=git('hash-object','--path='+name,str(actual)).decode().strip()
            if filtered!=oid:
                raise ValueError('Working source differs from committed/index source: '+name)
            if raw!=data:
                if raw.replace(b'\r\n',b'\n')!=data:
                    raise ValueError('Unexpected transformation beyond CRLF/LF: '+name)
                normalized.append(name)
    mapping={r['path']:r['sha256'] for r in rows}
    fingerprint=sha256(json.dumps(mapping,sort_keys=True,separators=(',',':')).encode())
    identity={'schema_version':'git_blob_source_release_v1','release_id':RELEASE_ID,
              'commit':None if ref=='INDEX' else git('rev-parse',ref+'^{commit}').decode().strip(),
              'files':rows,'source_set_sha256':fingerprint,
              'representation':'Git blob bytes; excludes manifest output itself'}
    checks={'check_worktree':check_worktree,'file_count':len(rows),
            'raw_worktree_source_set_sha256':sha256(json.dumps(raw_hashes,sort_keys=True,separators=(',',':')).encode()) if check_worktree else None,
            'crlf_normalized_paths':normalized,'crlf_normalized_file_count':len(normalized),
            'source_set_sha256':fingerprint}
    return identity,checks


def write_identical_or_new(path,data):
    if path.exists():
        if path.read_bytes()!=data:
            raise FileExistsError('Refusing to overwrite different evidence: '+str(path))
        return
    with path.open('xb') as stream:
        stream.write(data)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref',default=RELEASE_ID)
    parser.add_argument('--check-worktree',action='store_true')
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(argv)
    manifest,checks=inspect(args.ref,args.check_worktree)
    output=args.output_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(manifest,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode()
    checks['manifest_sha256']=sha256(raw)
    write_identical_or_new(output/'source_manifest.json',raw)
    write_identical_or_new(output/'checkout_verification.json',
                          (json.dumps(checks,sort_keys=True,indent=2)+'\n').encode())
    print(json.dumps({k:v for k,v in checks.items() if k!='crlf_normalized_paths'},indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
