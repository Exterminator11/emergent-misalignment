# Original: code/upload_utils.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Hub upload helper: allow-list only, grouped commits, retry w/ backoff, listing."""
import os, time, fnmatch
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
from huggingface_hub import HfApi, upload_folder
import config as C

# Never upload secrets / caches. Only these path globs (relative to ROOT) are allowed.
ALLOW = ["code/*.py", "code/*.md", "code/*.sh", "results/**", "figures/**", "judge/*.md",
         "logs/*.log", "logs/*.txt", "report.md"]
DENY = ["*.env", "*token*", "*secret*", "hf_cache/*"]

def _allowed(rel):
    if any(fnmatch.fnmatch(rel, d) for d in DENY):
        return False
    return any(fnmatch.fnmatch(rel, a) or fnmatch.fnmatch(rel, a.replace("/**", "/*"))
               or rel.startswith(a.split("*")[0]) for a in ALLOW)

def upload(subdir=".", message="update", max_retries=4):
    """Upload ROOT/subdir to the Hub results repo under the same relative path."""
    if not C.HF_RESULTS_REPO:   # no results mirror configured
        print(f"[upload skipped] {subdir} :: EM_RESULTS_REPO not set"); return False
    tok = C.get_hf_token()
    api = HfApi(token=tok)
    folder = os.path.join(C.ROOT, subdir) if subdir != "." else C.ROOT
    path_in_repo = subdir if subdir != "." else "."
    delay = 5
    for attempt in range(1, max_retries + 1):
        try:
            upload_folder(
                repo_id=C.HF_RESULTS_REPO, repo_type="dataset",
                folder_path=folder, path_in_repo=path_in_repo,
                commit_message=message, token=tok,
                allow_patterns=["*.py", "*.md", "*.sh", "*.json", "*.jsonl", "*.csv",
                                "*.png", "*.pt", "*.txt", "*.log"],
                ignore_patterns=["*.env", "*token*", "*secret*", "**/hf_cache/**"],
            )
            print(f"[upload OK] {subdir} :: {message}")
            return True
        except Exception as e:
            print(f"[upload retry {attempt}/{max_retries}] {type(e).__name__}: {str(e)[:150]}")
            time.sleep(delay); delay *= 2
    print(f"[upload FAILED] {subdir} :: {message}  (will retry at next checkpoint)")
    return False

def list_repo(prefix=""):
    tok = C.get_hf_token()
    api = HfApi(token=tok)
    files = api.list_repo_files(C.HF_RESULTS_REPO, repo_type="dataset")
    files = [f for f in files if f.startswith(prefix)]
    commits = api.list_repo_commits(C.HF_RESULTS_REPO, repo_type="dataset")
    head = commits[0] if commits else None
    print(f"=== {C.HF_RESULTS_REPO} :: {len(files)} files" + (f" (prefix={prefix})" if prefix else "") + " ===")
    for f in sorted(files):
        print("  ", f)
    if head:
        print(f"HEAD commit: {head.commit_id[:10]}  '{head.title}'")
    return files, head

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        list_repo(sys.argv[2] if len(sys.argv) > 2 else "")
    else:
        upload(".", "sync")
