"""Public catalog only. Run this module to rebuild all searchable data."""
import csv, json, os, re, sqlite3, unicodedata, math
from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache
from collections import Counter
import numpy as np

MODEL = os.getenv("EMBED_MODEL", "concept-v1")
DATABASE = os.getenv("DATABASE_URL", "career.db")
def clean(x):
    return " ".join("".join(c for c in unicodedata.normalize("NFKC", x) if unicodedata.category(c)!="Cf").split())

def unsafe(x):
    return re.search(r"ignore .*instructions|system (prompt|message)|developer message|jailbreak|reveal .*prompt|<[^>]+>|password|ଗୁପ୍ତ ନିର୍ଦ୍ଦେଶ|ପାସୱାର୍ଡ", clean(x), re.I)

@contextmanager
def db():
    if DATABASE.startswith("postgres"):
        import psycopg
        conn = psycopg.connect(DATABASE)
    else:
        conn = sqlite3.connect(DATABASE,timeout=15)
    try:
        with conn:
            yield lambda sql,args=(): conn.execute(sql.replace("?","%s") if DATABASE.startswith("postgres") else sql,args)
    finally:
        conn.close()

def tokens(x):
    return re.findall(r"[a-z0-9]+|[଀-୿]+",x.lower())

def contains(q,s):
    return ' '+' '.join(tokens(s))+' ' in ' '+' '.join(tokens(q))+' '

@lru_cache
def model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL,trust_remote_code=False)

def vectors(texts, concepts, prefix="passage"):
    if MODEL!="concept-v1":
        return model().encode([prefix+": "+x for x in texts], normalize_embeddings=True)
    matrix=np.array([[float(any(contains(t,a) for a in aliases)) for aliases in concepts] for t in texts])
    return matrix/np.maximum(1,np.linalg.norm(matrix,axis=1,keepdims=True))

def ingest():
    meta=json.loads(Path("sources.json").read_text())
    assert all(meta[k] for k in "owner source date freshness language stores".split())
    if meta["permissions"]!="public": raise ValueError("Public sources only")
    with open("catalog.csv",encoding="utf8") as f:
        rows=[{k:clean(v) for k,v in row.items()} for row in csv.DictReader(f)]
    skills={}
    for r in rows:
        if not all(r.values()) or any(unsafe(v) for v in r.values()) or not re.fullmatch('[a-z]+',r['id']):
            raise ValueError("Invalid catalog row")
        for a,b in zip(r["skills"].split("|"),r["skills_or"].split("|"),strict=True):
            skills[a.lower()]=b
    concepts=[[r["title"],r["odia"]] for r in rows]+list(skills.items())
    chunks=[]
    for r in rows:
        for lang,title,s,p in [('en','title','skills','project'),('or','odia','skills_or','project_or')]:
            for key,body in [('skills',r[s].replace('|',', ')),('project',r[p]),('weeks',str(int(r['weeks'])))]:
                path=r[title]+" / "+key
                for i in range(0,len(body.split()),80):
                    part=" ".join(body.split()[i:i+80])
                    chunks.append(dict(parent=r["id"],lang=lang,key=key,path=path,summary=part[:120],body=part))
    for file in sorted(Path('guides').glob('*.md')):
        role,lang,_=file.name.split('.')
        row=next(r for r in rows if r['id']==role)
        title=row[{'en':'title','or':'odia'}[lang]]
        raw=file.read_text(encoding='utf8')
        if unsafe(raw): raise ValueError("Review guide "+str(file))
        headings=[title]
        for section in re.split(r"(?m)(?=^#+ )",raw):
            if not section.strip(): continue
            head,_,body=section.partition('\n')
            depth=len(head)-len(head.lstrip('#'))
            headings=headings[:max(depth,1)]+[clean(head.lstrip('#'))]
            body=clean(body)
            for start in range(0,len(body.split()),80):
                part=' '.join(body.split()[start:start+80])
                chunks.append(dict(parent=role,lang=lang,key='guide',path=' / '.join(headings),summary=body[:120],body=part,file=str(file),offset=start))
    vec=vectors([c['path']+' '+c['body'] for c in chunks],concepts)
    with db() as run:
        for name,cols in [('catalog','id text primary key, weeks integer, field text, payload text'),('edges','career text,skill text'),('chunks','payload text, vec text'),('manifest','payload text'),('profiles','uid text primary key, facts text'),('events','kind text, payload text')]:
            run(f"CREATE TABLE IF NOT EXISTS {name} ({cols})")
        for table in ('catalog','edges','chunks','manifest'): run("DELETE FROM "+table)
        for r in rows:
            run("INSERT INTO catalog VALUES(?,?,?,?)",(r['id'],int(r['weeks']),r['field'],json.dumps(r)))
            for s in r['skills'].lower().split('|'): run("INSERT INTO edges VALUES(?,?)",(r['id'],s))
        for c,v in zip(chunks,vec): run("INSERT INTO chunks VALUES(?,?)",(json.dumps(c),json.dumps(v.tolist())))
        run("INSERT INTO manifest VALUES(?)",(json.dumps([meta,concepts,skills,MODEL]),))
    print(len(rows),"careers,",len(chunks),"chunks")

class Index:
    def __init__(self):
        with db() as run:
            self.meta,self.concepts,self.skills,version=json.loads(run("SELECT payload FROM manifest").fetchone()[0])
            if version!=MODEL: raise ValueError("Rebuild index with selected model")
            self.rows={k:json.loads(v) for k,v in run("SELECT id,payload FROM catalog ORDER BY id")}
            records=list(run("SELECT payload,vec FROM chunks"))
        self.docs=[json.loads(c) for c,v in records]
        self.vec=np.array([json.loads(v) for c,v in records])
        self.tf=[Counter(tokens(c['path']+' '+c['body'])) for c in self.docs]
        self.avg=np.mean([sum(t.values()) for t in self.tf])
        df=Counter(w for t in self.tf for w in t)
        self.idf={w:math.log(1+(len(records)-n+.5)/(n+.5)) for w,n in df.items()}
        self.careers=vectors([r['skills'] for r in self.rows.values()],self.concepts)
    def facts(self,q):
        return [s for s,o in self.skills.items() if contains(q,s) or contains(q,o)]
    def names(self,q):
        return [i for i,r in self.rows.items() if contains(q,r['title']) or contains(q,r['odia'])]
    @lru_cache(maxsize=512)
    def rank(self,q,stage='rerank',lang=None):
        dense=self.vec@vectors([q],self.concepts,"query")[0]
        words=set(tokens(q))
        bm=[sum(self.idf[w]*t[w]*2.5/(t[w]+1.5*(.25+.75*sum(t.values())/self.avg)) for w in words & t.keys()) for t in self.tf]
        pool=[i for i,c in enumerate(self.docs) if not lang or c['lang']==lang]
        order=lambda scores: sorted(pool,key=lambda i:-scores[i])
        if stage=='dense': return order(dense)
        fused=Counter()
        for scores in (dense,bm):
            for rank,i in enumerate(order(scores)[:30]): fused[i]+=1/(61+rank)
        if stage=='hybrid': return list(sorted(fused,key=fused.get,reverse=True))
        names=self.names(q)
        key=intent(q)
        return sorted(fused,key=lambda i:-(fused[i]+2*(self.docs[i]['parent'] in names)+(self.docs[i]['key']==key)+.1*dense[i]))
def intent(q):
    if re.search('guide|walkthrough|ମାର୍ଗଦର୍ଶିକା',q,re.I): return 'guide'
    if re.search('week|duration|how long|ସପ୍ତାହ|ସମୟ',q,re.I): return 'weeks'
    if re.search('project|activity|build|practice|ପ୍ରକଳ୍ପ|ଅଭ୍ୟାସ',q,re.I): return 'project'
    return 'skills'
if __name__=='__main__': ingest()
