# SPDX-License-Identifier: Apache-2.0
"""On-demand pinned public checkpoint download, SHA/Git verification, no execution."""
import argparse,base64,hashlib,json
from pathlib import Path
import urllib.request
from training_public.terrain_getup_frnet_transfer_v06 import SHA,GIT_BLOB
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    req=urllib.request.Request("https://api.github.com/repos/lu-yidan/FR-Net/git/blobs/"+GIT_BLOB,headers={"User-Agent":"Go2-Recovery-Research","Accept":"application/vnd.github+json"})
    with urllib.request.urlopen(req,timeout=60) as f:r=json.loads(f.read(9_000_000))
    raw=base64.b64decode(r["content"],validate=False)
    if len(raw)!=5867563 or hashlib.sha256(raw).hexdigest()!=SHA or hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=GIT_BLOB:raise ValueError("integrity")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(raw);print("verified",SHA)
if __name__=="__main__":main()
