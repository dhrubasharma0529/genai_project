import sys
from pathlib import Path

from huggingface_hub import snapshot_download

repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct"
print(snapshot_download(repo, local_dir=Path(__file__).parent / repo.split("/")[1]))
