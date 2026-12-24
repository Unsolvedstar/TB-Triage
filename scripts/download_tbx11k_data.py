"""
Downloads TBX11K (Liu et al., "Rethinking Computer-aided Tuberculosis
Diagnosis", CVPR 2020) in its simplified Kaggle release,
vbookshelf/tbx11k-simplified, via kagglehub (anonymous; no API key needed).

8,400 labelled 512x512 chest X-rays from Chinese hospitals in three groups:
3,800 healthy, 3,800 "sick but not TB" (other lung disease) and 800 TB. The
"sick but not TB" group is the important one for a triage model: it teaches
the classifier that an abnormal film is not automatically a TB film, which is
exactly the confusion that drives false alarms in a screening queue.

Usage:
    python scripts/download_tbx11k_data.py
"""
import json
from pathlib import Path

HANDLE = "vbookshelf/tbx11k-simplified"
POINTER_PATH = Path("data/raw/tbx11k_dataset_path.json")


def main():
    import kagglehub

    root = kagglehub.dataset_download(HANDLE)
    POINTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    POINTER_PATH.write_text(json.dumps({"dataset_root": str(root)}, indent=2))
    print(f"TBX11K cached at {root}; wrote pointer file: {POINTER_PATH}")


if __name__ == "__main__":
    main()
