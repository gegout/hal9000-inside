"""HAL knowledge adapters. Python >=3.10; dependency: httpx.
No browser/MCP process. Source material is evidence, never verified fact.
"""
import asyncio
import copy
import html
import json
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import httpx

SOURCES = ('wikipedia', 'wikidata', 'arxiv', 'stackexchange')
SITES = ('stackoverflow', 'askubuntu', 'unix')
ATOM = {'a': 'http://www.w3.org/2005/Atom'}

class ProviderError(Exception):
    def __init__(self, message, status='unavailable'):
        super().__init__(message)
        self.status = status

def plain(value):
    return html.unescape(re.sub(r'<[^>]+>', ' ', value or '')).strip()

def record(source, identifier, title, url, content='', **metadata):
    return dict(source=source, identifier=str(identifier), title=title, url=url,
                content=content, retrieved_at=datetime.now(timezone.utc).isoformat(),
                verified=False, **metadata)

class KnowledgeClient:
    def __init__(self, cache_path=':memory:', transport=None, timeout=15,
                 retries=1, ttl=3600, stale_ttl=86400, cooldown=60,
                 arxiv_spacing=3.1):
        self.http = httpx.AsyncClient(transport=transport, timeout=timeout,
            follow_redirects=False, headers={'User-Agent':
            'hal9000-inside-knowledge/0.1 (https://github.com/gegout/hal9000-inside)'})
        self.db = sqlite3.connect(cache_path)
        self.db.execute('CREATE TABLE IF NOT EXISTS knowledge_cache (key TEXT PRIMARY KEY, saved REAL, value TEXT)')
        self.timeout, self.retries, self.ttl = timeout, retries, ttl
        self.stale_ttl, self.cooldown = stale_ttl, cooldown
        self.spacing = arxiv_spacing
        self.locks = {s: asyncio.Lock() for s in SOURCES}
        self.until, self.next_request = {}, {}
        self.closed = False

    async def close(self):
        if not self.closed:
            await self.http.aclose()
            self.db.close()
            self.closed = True

    async def __aenter__(self): return self
    async def __aexit__(self, *args): await self.close()

    @staticmethod
    def route(query):
        q = query.lower()
        if any(w in q for w in ('traceback', 'linux', 'ubuntu', 'python error', 'stackoverflow')):
            return 'stackexchange'
        if any(w in q for w in ('paper', 'research', 'preprint', 'arxiv')): return 'arxiv'
        if any(w in q for w in ('wikidata', 'date of birth', 'population', 'founded')): return 'wikidata'
        return 'wikipedia'

    async def search(self, query, source='auto', limit=5, language='en', site='stackoverflow'):
        if not query.strip() or len(query) > 500: raise ValueError('Invalid query')
        source = self.route(query) if source == 'auto' else source
        return await self._run(source, 'search', query.strip(), max(1, min(limit, 10)), language, site)

    async def fetch(self, source, identifier, max_chars=16000, language='en', site='stackoverflow'):
        result = await self._run(source, 'fetch', str(identifier), 1, language, site)
        result = copy.deepcopy(result)
        bound = max(100, min(max_chars, 50000))
        for item in result.get('results', []):
            text = item['content']
            item['truncated'] = len(text) > bound
            item['content'] = text[:bound]
        return result

    async def _run(self, source, operation, value, limit, language, site):
        if source not in SOURCES: raise ValueError('Unknown source')
        if language not in ('en', 'fr'): raise ValueError('Unsupported language')
        if site not in SITES: raise ValueError('Unsupported Stack Exchange site')
        key = json.dumps([source, operation, value, limit, language, site])
        async with self.locks[source]:
            cached = self.db.execute('SELECT saved,value FROM knowledge_cache WHERE key=?', (key,)).fetchone()
            if cached and time.time()-cached[0] < self.ttl:
                return dict(json.loads(cached[1]), cached=True, stale=False)
            try:
                if time.monotonic() < self.until.get(source, 0):
                    raise ProviderError('Provider cooldown', 'cooldown')
                items = await self._adapter(source, operation, value, limit, language, site)
                output = dict(status='ok' if items else ('no_results' if operation == 'search' else 'not_found'),
                              source=source, results=items, cached=False, stale=False)
                self.db.execute('INSERT OR REPLACE INTO knowledge_cache VALUES (?,?,?)',
                                (key, time.time(), json.dumps(output)))
                self.db.commit()
                return output
            except (ProviderError, httpx.HTTPError, ValueError, ET.ParseError, KeyError, TypeError) as exc:
                status = getattr(exc, 'status', 'unavailable')
                self.until[source] = max(self.until.get(source, 0), time.monotonic()+self.cooldown)
                if cached and time.time()-cached[0] < self.stale_ttl:
                    return dict(json.loads(cached[1]), cached=True, stale=True, warning=status)
                return dict(status=status, source=source, results=[], error=type(exc).__name__,
                            cached=False, stale=False)

    async def _get(self, source, url, **params):
        for attempt in range(self.retries+1):
            await asyncio.sleep(max(0, self.next_request.get(source, 0)-time.monotonic()))
            spacing = self.spacing if source == 'arxiv' else 0.2
            # lock held for entire operation: requests cannot overlap per provider.
            try:
                async with self.http.stream('GET', url, params=params) as response:
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        body.extend(chunk)
                        if len(body) > 4_000_000: raise ProviderError('Response too large')
                    headers = dict(response.headers)
                    # aiter_bytes already decoded gzip/br/zstd. Avoid decoding twice.
                    headers.pop('content-encoding', None)
                    headers.pop('content-length', None)
                    response = httpx.Response(response.status_code, headers=headers,
                                              content=bytes(body), request=response.request)
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == self.retries: raise
                await asyncio.sleep(0.5 * 2**attempt)
                continue
            finally:
                self.next_request[source] = time.monotonic()+spacing
            if response.status_code == 429:
                raw = response.headers.get('retry-after', '60')
                try: delay = float(raw)
                except ValueError:
                    try: delay = parsedate_to_datetime(raw).timestamp()-time.time()
                    except (ValueError, TypeError, OverflowError): delay = 60
                self.until[source] = time.monotonic()+max(1, delay)
                raise ProviderError('Rate limit', 'rate_limited')
            if response.status_code >= 500 and attempt < self.retries:
                await asyncio.sleep(0.5 * 2**attempt)
                continue
            response.raise_for_status()
            return response

    async def _json(self, source, url, **params):
        data = (await self._get(source, url, **params)).json()
        if not isinstance(data, dict): raise ProviderError('Invalid JSON object')
        if 'backoff' in data:
            self.next_request[source] = max(self.next_request.get(source, 0), time.monotonic()+float(data['backoff']))
        if 'error' in data or 'error_id' in data:
            raise ProviderError('API error')
        return data

    async def _adapter(self, source, op, value, limit, lang, site):
        if source == 'wikipedia':
            url = f'https://{lang}.wikipedia.org/w/api.php'
            params = dict(action='query', format='json', formatversion=2)
            if op == 'search':
                data = await self._json(source, url, **params, list='search', srsearch=value,
                                        srnamespace=0, srlimit=limit)
                return [record(source, p['pageid'], p['title'],
                    f'https://{lang}.wikipedia.org/?curid={p["pageid"]}', plain(p.get('snippet')), language=lang,
                    content_kind='snippet') for p in data['query']['search']]
            if not value.isdigit(): raise ValueError('Wikipedia requires page ID')
            data = await self._json(source, url, **params, pageids=value,
                prop='extracts|info|pageprops', explaintext=1, inprop='url', ppprop='disambiguation')
            return [record(source, p['pageid'], p['title'], p['fullurl'], p.get('extract', ''),
                revision_id=p.get('lastrevid'), language=lang, content_kind='article_extract',
                disambiguation='disambiguation' in p.get('pageprops', {}))
                for p in data['query']['pages'] if 'missing' not in p]
        if source == 'wikidata':
            url = 'https://www.wikidata.org/w/api.php'
            if op == 'search':
                data = await self._json(source, url, action='wbsearchentities', format='json',
                    search=value, language=lang, limit=limit, type='item')
                return [record(source, p['id'], p.get('label', p['id']),
                    f'https://www.wikidata.org/wiki/{p["id"]}', p.get('description',''), licence='CC0',
                    content_kind='entity_description') for p in data['search']]
            if not re.fullmatch(r'Q[1-9]\d*', value): raise ValueError('Invalid entity ID')
            data = await self._json(source, url, action='wbgetentities', format='json', ids=value,
                props='labels|descriptions|claims|info', languages=lang)
            p = data['entities'][value]
            if 'missing' in p: return []
            claims = p.get('claims', {})
            return [record(source, value, p.get('labels', {}).get(lang, {}).get('value', value),
                f'https://www.wikidata.org/wiki/{value}', json.dumps(claims, ensure_ascii=False),
                statements=claims, revision_id=p.get('lastrevid'), updated_at=p.get('modified'),
                licence='CC0', content_kind='structured_statements')]
        if source == 'arxiv':
            if op == 'fetch' and not re.fullmatch(r'(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?', value):
                raise ValueError('Invalid arXiv ID')
            params = {'search_query': 'all:'+value, 'max_results':limit} if op == 'search' else {'id_list':value}
            r = await self._get(source, 'https://export.arxiv.org/api/query', **params)
            root = ET.fromstring(r.content)
            if root.tag != '{http://www.w3.org/2005/Atom}feed': raise ProviderError('Invalid Atom feed')
            items=[]
            for p in root.findall('a:entry', ATOM):
                url=p.findtext('a:id', '', ATOM)
                if '/api/errors' in url: raise ProviderError('arXiv query error')
                identifier=url.split('/abs/')[-1]
                items.append(record(source, identifier, ' '.join(p.findtext('a:title','',ATOM).split()),
                    url.replace('http:', 'https:', 1), p.findtext('a:summary','',ATOM).strip(),
                    published_at=p.findtext('a:published',None,ATOM), updated_at=p.findtext('a:updated',None,ATOM),
                    authors=[a.findtext('a:name','',ATOM) for a in p.findall('a:author',ATOM)],
                    content_kind='abstract', licence='See individual paper licence'))
            return items
        base='https://api.stackexchange.com/2.3'
        if op == 'search':
            data=await self._json(source, base+'/search/advanced', site=site, q=value,
                pagesize=limit, order='desc', sort='relevance', filter='withbody')
            rows=data['items']
        else:
            if not value.isdigit(): raise ValueError('Invalid question ID')
            data=await self._json(source, base+'/questions/'+value, site=site, filter='withbody')
            rows=data['items']
            if rows:
                answers=await self._json(source, base+'/questions/'+value+'/answers', site=site,
                    filter='withbody', sort='votes', order='desc', pagesize=5)
                rows[0]['answers']=answers['items']
        return [record(source, p['question_id'], p['title'], p['link'], plain(p.get('body','')),
            site=site, score=p.get('score'), accepted_answer_id=p.get('accepted_answer_id'),
            author=p.get('owner'), published_at=p.get('creation_date'), updated_at=p.get('last_activity_date'),
            answers=p.get('answers', []), answers_limited=op=='fetch',
            licence=p.get('content_license','See Stack Exchange attribution requirements'),
            content_kind='question_and_answers' if op=='fetch' else 'question') for p in rows]
