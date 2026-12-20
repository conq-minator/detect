import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_DIR = Path(__file__).resolve().parent
SPACE_NAME = os.getenv("HF_SPACE_NAME", "fogvision-adas")

SPACE_README_HEADER = """---
title: FogVision ADAS
emoji: 🌫️
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
short_description: Real-time foggy road hazard detection (ONNX Web)
---

"""


def main():
    token = (os.getenv("HF_TOKEN") or "").strip() or None
    api = HfApi(token=token)
    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/{SPACE_NAME}"

    print(f"Authenticated as: {username}")
    print(f"Creating/updating free Hugging Face Static Space: {repo_id}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "models").mkdir()

        # Copy all frontend files and subdirectories (e.g. assets/) to Space root
        shutil.copytree(PROJECT_DIR / "frontend", stage, dirs_exist_ok=True)

        # Copy ONNX models into ./models/ for in-browser onnxruntime-web inference
        for f in (PROJECT_DIR / "models").glob("*.onnx"):
            shutil.copy2(f, stage / "models" / f.name)

        root_readme = PROJECT_DIR.parent / "README.md"
        readme_src = root_readme if root_readme.exists() else (PROJECT_DIR / "README.md")
        readme_body = readme_src.read_text(encoding="utf-8")
        (stage / "README.md").write_text(SPACE_README_HEADER + readme_body, encoding="utf-8")

        print("Uploading Static Space files + ONNX weights to Hugging Face...")
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy FogVision ADAS Static Space (in-browser ONNX Runtime Web)",
        )

    info = api.space_info(repo_id)
    print(f"\nSpace deployed: https://huggingface.co/spaces/{repo_id}")
    print(f"Direct HTTPS App URL: {info.host}")


if __name__ == "__main__":
    main()
