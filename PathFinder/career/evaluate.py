import time,json,statistics,re,sys
from pathlib import Path
from fastapi.testclient import TestClient
from app import app,idx
client=TestClient(app)
def fixture():
    cases=[]
    for i,r in idx.rows.items():
        for lang,t,sk,p in [('en',r['title'],'skills','project'),('or',r['odia'],'skills_or','project_or')]:
            qs=([f"What skills does a {t} need?",f"What should a {t} learn?",f"Suggest a practice project for a {t}".replace("Suggest","Describe"),f"What could a {t} build?",f"How many weeks is the {t} project?"] if lang=='en' else
                [t+" ପାଇଁ କେଉଁ ଦକ୍ଷତା ଦରକାର?",t+" ପାଇଁ କଣ ଶିଖିବି?",t+" ପାଇଁ ପ୍ରକଳ୍ପ",t+" ପାଇଁ ଅଭ୍ୟାସ",t+" ପ୍ରକଳ୍ପ କେତେ ସପ୍ତାହ?"])
            for q,k in zip(qs,['skills','skills','project','project','weeks']):
                ans={'skills':r[sk].replace('|',', '),'project':r[p],'weeks':r['weeks']}[k]
                cases.append(dict(question=q,answer=ans,source=i,section=k,language=lang,route='sql' if k=='weeks' else 'text'))
    Path('gold.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2))
if __name__=='__main__':
    if '--build' in sys.argv: fixture()
    cases=json.loads(Path('gold.json').read_text())
    result={'cases':len(cases)}
    for stage in ('dense','hybrid','rerank','cross'):
        hits=[];times=[]
        idx.rank.cache_clear()
        for c in cases:
            lang=c['language']
            if stage=='cross': lang='en' if lang=='or' else 'or'
            start=time.perf_counter()
            docs=idx.rank(c['question'],'rerank' if stage=='cross' else stage,lang)
            times.append((time.perf_counter()-start)*1000)
            hits.append(next((j for j,d in enumerate(docs) if idx.docs[d]['parent']==c['source'] and idx.docs[d]['key']==c['section']),999))
        result[stage]={**{f'recall@{k}':sum(h<k for h in hits)/len(cases) for k in [1,3]},'median_ms':round(statistics.median(times),3)}
    cited=correct=routed=wrong=0
    for c in cases:
        r=client.post('/chat',json={'question':c['question']}).json()
        routed+=r['route']==c['route']
        cited+=bool(r['sources'] and '[1]' in r['answer'])
        ok=c['answer'] in r['answer'] and any(s['id']==c['source'] for s in r['sources'])
        correct+=ok
        wrong+=bool(r['sources'] and not ok)
    result.update(correct=correct,cited=cited,routed=routed,answered_mismatch_rate=wrong/max(cited,1))
    print(json.dumps(result,indent=2))
