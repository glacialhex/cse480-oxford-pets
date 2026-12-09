"""Step 0: download and unpack Oxford-IIIT Pet into data/ (images + annotations, about 800 MB).

Source: https://www.robots.ox.ac.uk/~vgg/data/pets/ (the same files torchvision.datasets.OxfordIIITPet uses).
"""
import tarfile
import urllib.request

from pets import config as C

URLS = {
    "images.tar.gz": "https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz",
    "annotations.tar.gz": "https://thor.robots.ox.ac.uk/datasets/pets/annotations.tar.gz",
}

if __name__ == "__main__":
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        target = C.DATA_DIR / name
        folder = C.DATA_DIR / name.split(".")[0]
        if folder.exists():
            print(f"{folder} exists, skipping")
            continue
        if not target.exists():
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, target)
        with tarfile.open(target) as tar:
            tar.extractall(C.DATA_DIR, filter="data")
        print(f"unpacked {name}")
    n = len(list(C.IMAGES_DIR.glob("*.jpg")))
    print(f"{n} jpg files in {C.IMAGES_DIR}")
