from pathlib import Path
from urllib.request import urlopen, Request
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, time
import ssl, certifi

ROOT = Path(__file__).resolve().parents[1] / 'data'
JOBS = [(ds, f'{prefix}{s:02d}{split}.mat')
        for ds, prefix in [('001-2014', 'A'), ('004-2014', 'B')]
        for s in range(1,10) for split in ['T','E']]

def download(job):
    ds, name = job
    dest = ROOT / ds / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://lampx.tugraz.at/~bci/database/{ds}/{name}'
    if not dest.exists():
        for attempt in range(3):
            try:
                req=Request(url,headers={'User-Agent':'Mozilla/5.0'})
                with urlopen(req,timeout=90,context=ssl.create_default_context(cafile=certifi.where())) as r, dest.with_suffix('.part').open('wb') as f:
                    while chunk:=r.read(1024*1024): f.write(chunk)
                dest.with_suffix('.part').replace(dest)
                break
            except Exception:
                if attempt==2: raise
                time.sleep(2)
    sha=hashlib.sha256(dest.read_bytes()).hexdigest()
    return dict(dataset=ds,file=name,bytes=dest.stat().st_size,sha256=sha,url=url)

if __name__=='__main__':
    records=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(download,j):j for j in JOBS}
        for f in as_completed(futures):
            try:
                row=f.result();records.append(row)
                print(json.dumps(row),flush=True)
            except Exception as e: print('FAILED',futures[f],repr(e),flush=True)
            (ROOT/'download_manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
