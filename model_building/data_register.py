import os
from huggingface_hub import HfApi

# Load token from environment
access_key = os.getenv("HF_TOKEN")
api = HfApi(token=access_key)

repo_id = "vinaykumartv/tourism-project-data"   # <-- your actual username/repo
repo_type = "dataset"

# Ensure the repo exists (creates if missing)
api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True)

# Upload all files in the data folder
api.upload_folder(
    folder_path="data",
    repo_id=repo_id,
    repo_type=repo_type,
    commit_message="Upload dataset files"   # optional but recommended
)

print(f"✅ Dataset uploaded successfully to {repo_id}")
