# SPDX-License-Identifier: Apache-2.0
"""Fetch only immutable, hash-pinned public assets; fail closed on mismatch."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "assets" / "asset_lock.json"

def verified(path, item):
    return path.is_file() and path.stat().st_size == item["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]

def validate_or_absent(path,item):
    if path.exists() and not verified(path,item):
        raise ValueError(f"Existing asset has unexpected bytes: {item['path']}")

def install_bytes(p,b,item):
    if len(b)!=item["bytes"] or hashlib.sha256(b).hexdigest()!=item["sha256"]:
        raise ValueError(f"Asset integrity failure: {item['path']}")
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".partial");tmp.write_bytes(b);tmp.replace(p)

def fetch_go2(items,cache,revision):
    missing=[]
    for item in items:
        p=cache/item["path"];validate_or_absent(p,item)
        if not verified(p,item):missing.append(item)
    if missing:
        # Fetch the exact repository commit, with sparse checkout to avoid
        # unrelated 3D models. This is more robust than 18 separate raw URLs.
        cache.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="menagerie-",dir=cache) as tmp:
            base=Path(tmp)
            def git(*args):
                subprocess.run(["git","-C",str(base),*args],check=True,stdout=subprocess.DEVNULL)
            git("init","-q")
            git("remote","add","origin","https://github.com/google-deepmind/mujoco_menagerie.git")
            git("config","remote.origin.promisor","true")
            git("config","remote.origin.partialclonefilter","blob:none")
            git("sparse-checkout","init","--cone")
            git("sparse-checkout","set","unitree_go2")
            git("fetch","--depth=1","--filter=blob:none","origin",revision)
            git("checkout","--detach","FETCH_HEAD")
            got=subprocess.check_output(["git","-C",str(base),"rev-parse","HEAD"],text=True).strip()
            if got!=revision:raise ValueError("Menagerie revision mismatch")
            for item in missing:
                rel=item["path"].removeprefix("go2/")
                install_bytes(cache/item["path"],(base/"unitree_go2"/rel).read_bytes(),item)
    for item in items:print("verified",item["path"],flush=True)

def fetch_policy(item,cache):
    p=cache/item["path"];validate_or_absent(p,item)
    if verified(p,item):return item["path"]
    request=urllib.request.Request(item["url"],headers={"User-Agent":"Go2-Embodied-Rescue-Benchmark/1"})
    for i in range(3):
        try:
            with urllib.request.urlopen(request,timeout=90) as response:b=response.read(item["bytes"]+1)
            break
        except (urllib.error.URLError,TimeoutError):
            if i==2:raise
            time.sleep(1+i)
    install_bytes(p,b,item)
    return item["path"]

def ensure_assets(cache):
    cache=Path(cache).resolve()
    manifest=json.loads(LOCK.read_text(encoding="utf-8"));items=manifest["files"]
    fetch_go2([i for i in items if i["path"].startswith("go2/")],cache,manifest["go2_revision"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for name in pool.map(lambda item:fetch_policy(item,cache),[i for i in items if i["path"].startswith("policy/")]):
            print("verified",name,flush=True)
    return cache

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    ensure_assets(p.parse_args().cache)
