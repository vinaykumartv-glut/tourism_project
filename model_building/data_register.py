import os
import glob
from huggingface_hub import HfApi

# Load token from environment
access_key = os.getenv("HF_TOKEN")
api = HfApi(token=access_key)

repo_id = "vinaykumartv/tourism-project-data"   # <-- replace with your actual username/repo
repo_type = "dataset"

# Ensure the repo exists
api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True)

# Upload each file in the data folder individually
for file_path in glob.glob("data/*"):
    filename = os.path.basename(file_path)
    print(f"Uploading {filename}...")
    api.upload_file(
        path_or_fileobj=file_path,
        path_in_repo=filename,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=f"Upload {filename}"
    )

print(f"✅ All files uploaded successfully to {repo_id}")
