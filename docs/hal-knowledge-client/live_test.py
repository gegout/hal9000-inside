import asyncio,json,time
from knowledge import KnowledgeClient

async def main():
    reports=[]
    async with KnowledgeClient(retries=0,timeout=18) as c:
        async def check(source,query):
            t=time.monotonic()
            try:
                s=await asyncio.wait_for(c.search(query,source=source,limit=2),25)
                row=dict(source=source,query=query,search_status=s['status'],count=len(s['results']))
                if s['results']:
                    f=await asyncio.wait_for(c.fetch(source,s['results'][0]['identifier']),25)
                    row.update(fetch_status=f['status'], fetched=len(f['results']))
                    if f['results']:
                        p=f['results'][0]
                        row.update(title=p['title'],url=p['url'],characters=len(p['content']))
                else: row['error']=s.get('error')
            except Exception as e: row=dict(source=source,error=type(e).__name__)
            row['elapsed_seconds']=round(time.monotonic()-t,2)
            reports.append(row)
            print(json.dumps(row),flush=True)
        await asyncio.gather(*(check(s,q) for s,q in [('wikipedia','memory consolidation'),('wikidata','Ubuntu'),('arxiv','transformer'),('stackexchange','python asyncio')]))
    with open('live_results.json','w') as f: json.dump(reports,f,indent=2)

if __name__=='__main__': asyncio.run(main())
