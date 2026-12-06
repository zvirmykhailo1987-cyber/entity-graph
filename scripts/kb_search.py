import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

UA = {"User-Agent": "entity-graph-demo/0.1 (offline KB snapshot builder)"}
def get(params, tries=6):
    url = "https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode({**params, "format": "json"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 5) * (i + 1))
for name in sys.argv[1:]:
    res = get({"action": "wbsearchentities", "search": name, "language": "en", "limit": 4, "type": "item"})
    print(name, "=>", " | ".join(f"{s['id']} {s.get('label')} — {s.get('description','')}" for s in res.get("search", [])), flush=True)
    time.sleep(2)
