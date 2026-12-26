# SPDX-License-Identifier: Apache-2.0
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import urllib.error
from training_public import rough_reference_v04 as ref

class ReferenceFetchTests(unittest.TestCase):
    def setUp(self):
        self.body=b"public numerical fixture"
        self.entry={"path":str(ref.REFERENCE_SUBPATH),"url":"https://example.invalid/fixture","sha256":hashlib.sha256(self.body).hexdigest(),"bytes":len(self.body)}
        self.lock={"files":[self.entry],"source":"fixture","revision":"fixture"}
    def test_http_failure_falls_back_and_rechecks_digest(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(ref,"LOCK",self.lock),patch.object(ref.time,"sleep"),patch.object(ref.urllib.request,"urlopen",side_effect=urllib.error.URLError("unavailable")):
            dest=Path(tmp)
            def fallback(d,items):
                self.assertEqual(items,[self.entry]);ref._publish_reference(d/self.entry["path"],self.body,self.entry)
            with patch.object(ref,"_fetch_reference_git",side_effect=fallback) as f:
                p=ref.fetch_reference(dest)
                self.assertEqual(p.read_bytes(),self.body);f.assert_called_once()
    def test_digest_error_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(ref,"LOCK",self.lock):
            p=Path(tmp)/self.entry["path"];p.parent.mkdir(parents=True);p.write_bytes(b"bad")
            with patch.object(ref,"_fetch_reference_git") as fallback:
                with self.assertRaises(ValueError):ref.fetch_reference(Path(tmp))
                fallback.assert_not_called()
    def test_publish_rejects_bad_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"artifact"
            with self.assertRaises(ValueError):ref._publish_reference(p,b"unexpected",self.entry)
            self.assertFalse(p.exists())
