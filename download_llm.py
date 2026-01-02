from huggingface_hub import snapshot_download
from utils import get_config

config = get_config()

REPO_ID = config["llm_repo_id"]
LLM_LOCAL_DIR = config["llm_local_dir"]

path = snapshot_download(
    repo_id=REPO_ID,
    local_dir=LLM_LOCAL_DIR,
    resume_download=True
)

print("Downloaded to:", path)