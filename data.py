"""Download only published benchmark files and verify bytes before parsing."""
from hashlib import sha256
from pathlib import Path
import subprocess

SOURCES = {'train.jsonl': ('https://huggingface.co/datasets/vikhram-labs/IndicConBench/resolve/main/train.jsonl', '6026fb14fece0e06b7ccde8e0b0e3baf3476ed794fcdd182dc2d68f235de8688'), 'validation.jsonl': ('https://huggingface.co/datasets/vikhram-labs/IndicConBench/resolve/main/validation.jsonl', '73359b38c330d7105b3a9fe65bdb15793a9f2d1fddddc7c673b60c002c94b7aa'), 'test.jsonl': ('https://huggingface.co/datasets/vikhram-labs/IndicConBench/resolve/main/test.jsonl', '4f0f9be17024f7157fa65b4cc501633ba7e6f4ff4206b8281a72cf487871bac2')}


def prepare():
    for name, (url, digest) in SOURCES.items():
        path = Path(name)
        if not path.exists():
            subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", name], check=True)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data in {name}. Check the upstream release.")


if __name__ == "__main__":
    prepare()
