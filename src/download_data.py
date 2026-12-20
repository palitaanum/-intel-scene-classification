"""Download and extract the Intel Image Classification dataset into ./data.

    python -m src.download_data
"""
import urllib.request
import zipfile

from . import config as C

URL = "https://www.kaggle.com/api/v1/datasets/download/puneet6060/intel-image-classification"


def main():
    if C.TRAIN_DIR.exists():
        print("dataset already present:", C.DATA_DIR)
        return
    C.DATA_DIR.mkdir(exist_ok=True)
    archive = C.DATA_DIR / "intel.zip"
    print("downloading (~350 MB)...")
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(C.DATA_DIR)
    archive.unlink()
    print("done:", C.DATA_DIR)


if __name__ == "__main__":
    main()
