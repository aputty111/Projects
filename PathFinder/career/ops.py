"""Local operations, no admin HTTP surface."""
import sys,json,statistics,concurrent.futures,time
import httpx
from engine import db
def report(rows):
    if not rows: return
    p95=sorted(r['ms'] for r in rows)[int(.95*(len(rows)-1))]
    failures=sum(r['status']>=400 for r in rows)
    cost=statistics.mean(r.get('usd',0) for r in rows)
    print(json.dumps(dict(requests=len(rows),p95_ms=round(p95,2),failures=failures,mean_model_usd=cost),indent=2))
    if p95>1000 or failures or cost>.01: sys.exit(1)
def hit(i):
    start=time.perf_counter()
    q=['Skills for data analyst','Projects within 4 weeks','I enjoy coding','Related careers for journalist'][i%4]
    r=client.post('/chat',json={'question':q})
    return dict(ms=1000*(time.perf_counter()-start),status=r.status_code if r.is_success and r.json()['sources'] else 500)
if sys.argv[1]=='load':
    with httpx.Client(base_url=sys.argv[2],timeout=20,trust_env=False) as client,concurrent.futures.ThreadPoolExecutor(int(sys.argv[3])) as ex:
        rows=list(ex.map(hit,range(int(sys.argv[4]))))
        for row in rows: row.pop('usd',None)
        print("HTTP load only. See stats for model costs.")
        report(rows)
else:
    with db() as sql:
        rows=[json.loads(v) for v, in sql("SELECT payload FROM events WHERE kind=?",('trace' if sys.argv[1]=='stats' else sys.argv[1],))]
    if sys.argv[1]=='stats':
        from collections import Counter
        print(Counter(r['route'] for r in rows))
        report(rows)
    else: print(json.dumps(rows,indent=2))
