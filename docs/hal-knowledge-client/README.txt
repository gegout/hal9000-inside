HAL four-adapter knowledge client — tested reference implementation

Python >=3.10. Dependency tested: httpx 0.28.1. Optional socksio is needed only for SOCKS proxy environments (this test environment required it).
Install: python -m pip install 'httpx[socks]==0.28.1'
Offline tests: python -m unittest -v
Live tests (external network requests): python live_test.py

Usage:
  async with KnowledgeClient(cache_path='/your/data/knowledge-cache.sqlite3') as client:
      hits = await client.search('memory consolidation', source='wikipedia')
      if hits['results']:
          article = await client.fetch('wikipedia', hits['results'][0]['identifier'])

One long-lived instance per application/event loop. Wait for active tasks before close.
Default cache is in-memory; set a file path for persistence. The current SQLite access is synchronous and intended for modest workloads.
Routing is a simple explicit heuristic, not an evaluated intent classifier. Searches use English, except configurable en/fr on Wikimedia. Stack Exchange defaults to Stack Overflow; callers can set askubuntu or unix.

Live verification: four searches, each followed by fetching its first result for transport validation. Actual HAL must select a relevant result rather than automatically trusting the first. Results are in live_results.json. 12 fixture tests passed; unit_results.txt records output. Elapsed times include BOTH search and fetch; not standalone latency benchmarks.

Limitations: no HAL repository modifications or snap tests; not a production-complete search system. No cache size eviction, cross-process coordination, persistent quotas, overall-operation deadline, or request-level single-flight. Same-provider requests serialise and repeated successful calls reuse cache. Stale fallback is explicitly marked. max_chars bounds the primary content string, NOT all structured metadata: Wikidata statements and Stack Exchange answers require a total tool-output budget at integration. Statements preserve raw qualifiers/references; labels must be resolved separately. Stack Exchange fetch returns up to five highest-voted answers, may omit an accepted answer outside that set, and does not paginate. arXiv returns abstracts/metadata, not full papers. Wikipedia extracts omit some tables/references/media. Revision metadata is latest-page metadata, not a claim of an atomic historical extract. No automated corroboration; verified=False on evidence.

See ANTIGRAVITY_PROMPT.txt for integration and hardening instructions.
