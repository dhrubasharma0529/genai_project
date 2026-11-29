import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

out = Path(__file__).parent / "pdfs"
out.mkdir(parents=True, exist_ok=True)
tree = json.load(urllib.request.urlopen("https://api.github.com/repos/AI-App/Patronus-AI.FinanceBench/git/trees/main?recursive=1"))
files = [t for t in tree["tree"] if t["path"].startswith("pdfs/") and t["path"].endswith(".pdf")]


def get(t):
    dest = out / Path(t["path"]).name
    if dest.exists() and dest.stat().st_size == t["size"]:
        return None
    try:
        urllib.request.urlretrieve("https://raw.githubusercontent.com/AI-App/Patronus-AI.FinanceBench/main/" + urllib.parse.quote(t["path"]), dest)
        return None if dest.stat().st_size == t["size"] else f"size mismatch {dest.name}"
    except Exception as e:
        return f"{dest.name}: {e}"


with ThreadPoolExecutor(3) as ex:
    errors = [e for e in ex.map(get, files) if e]
print(f"{len(files) - len(errors)}/{len(files)} ok")
print("\n".join(errors))
