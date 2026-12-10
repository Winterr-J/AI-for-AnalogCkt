"""Synthetic Git representation tests; no index changes or experiment calls."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ActiveLearning.release import verify_source as release


class SourceReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path.cwd(),prefix='_release_test_')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.paths=['ActiveLearning/release/release_files.json','module.py']
        self.blobs={self.paths[0]:json.dumps(self.paths).encode(),self.paths[1]:b'x = 1\n'}
        for name,data in self.blobs.items():
            path=self.root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        self.addCleanup(patch.stopall)
        patch.object(release,'ROOT',self.root).start()
        patch.object(release,'git',side_effect=self.git).start()

    @staticmethod
    def oid(data):
        return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest().encode()

    def git(self,*args):
        if args[0]=='show':
            name=args[1].split(':',1)[1]
            return self.blobs[name]
        if args[0]=='rev-parse':
            if args[1].endswith('^{commit}'):
                return b'1'*40
            return self.oid(self.blobs[args[1].split(':',1)[1]])
        if args[0]=='hash-object':
            return self.oid(Path(args[-1]).read_bytes().replace(b'\r\n',b'\n'))
        raise AssertionError('Unexpected Git operation')

    def test_committed_manifest_reproduces_without_host_paths(self):
        first,checks=release.inspect('tag',True)
        second,_=release.inspect('tag',False)
        self.assertEqual(first,second)
        self.assertEqual(checks['crlf_normalized_file_count'],0)
        self.assertEqual(first['commit'],'1'*40)

    def test_crlf_and_lf_have_same_blob_identity_distinct_raw_bytes(self):
        before,first=release.inspect('tag',True)
        (self.root/'module.py').write_bytes(b'x = 1\r\n')
        after,second=release.inspect('tag',True)
        self.assertEqual(before,after)
        self.assertNotEqual(first['raw_worktree_source_set_sha256'],second['raw_worktree_source_set_sha256'])
        self.assertEqual(second['crlf_normalized_paths'],['module.py'])

    def test_uncommitted_required_source_is_rejected(self):
        (self.root/'module.py').write_bytes(b'x = 2\n')
        with self.assertRaises(ValueError):
            release.inspect('tag',True)

    def test_index_fingerprint_equals_commit_content(self):
        staged,_=release.inspect('INDEX',True)
        committed,_=release.inspect('tag',True)
        self.assertEqual(staged['source_set_sha256'],committed['source_set_sha256'])
        self.assertIsNone(staged['commit'])

    def test_duplicate_or_unsafe_paths_are_rejected(self):
        self.blobs[self.paths[0]]=json.dumps(['../outside','../outside']).encode()
        with self.assertRaises(ValueError):
            release.inspect('tag')

    def test_evidence_is_idempotent_and_different_bytes_are_not_overwritten(self):
        path=self.root/'evidence.json'
        release.write_identical_or_new(path,b'original')
        release.write_identical_or_new(path,b'original')
        with self.assertRaises(FileExistsError):
            release.write_identical_or_new(path,b'changed')
        self.assertEqual(path.read_bytes(),b'original')


if __name__=='__main__':
    unittest.main()
