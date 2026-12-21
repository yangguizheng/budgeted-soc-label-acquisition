from pathlib import Path
import hashlib,concurrent.futures,subprocess,time
url='https://media.githubusercontent.com/media/ristov/nad-cd/main/nad-cd.csv.bz2'
size=533393496
expected='ec8738e456f055e48ee99b73e377c4d54e7defa7ed6c7aea7c25f803add52c39'
base=Path('cache/parts')
base.mkdir(exist_ok=True,parents=True)
chunk=4*1024*1024
def fetch(a):
    b=min(a+chunk,size)-1
    f=base/str(a)
    if f.exists() and f.stat().st_size==b-a+1: return f
    for j in range(6):
        r=subprocess.run(['curl','--max-time','100','--connect-timeout','12','-sSfL','-o',str(f),'-w','%{response_code}','-r',f'{a}-{b}',url],capture_output=True)
        if r.returncode==0 and r.stdout==b'206' and f.stat().st_size==b-a+1:
            print(a,'done',flush=True)
            return f
        time.sleep(2**j)
    raise RuntimeError(str(a))
with concurrent.futures.ThreadPoolExecutor(10) as ex:
    files=list(ex.map(fetch,range(0,size,chunk)))
t=Path('cache/nad.bz2')
with t.open('wb') as w:
    for f in files: w.write(f.read_bytes())
assert hashlib.file_digest(t.open('rb'),'sha256').hexdigest()==expected
print('SHA256 passed')
