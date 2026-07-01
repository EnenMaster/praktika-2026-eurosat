import ssl
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

ssl._create_default_https_context = ssl._create_unverified_context

URL = "https://madm.dfki.de/files/sentinel/EuroSAT.zip"

RAW_DIR = Path("data/raw")
ZIP_PATH = RAW_DIR / "EuroSAT.zip"

RAW_DIR.mkdir(parents=True, exist_ok=True)

print("Скачивание EuroSAT...")
urlretrieve(URL, ZIP_PATH)

print("Распаковка...")
with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
    zip_ref.extractall(RAW_DIR)

print("Готово!")
print("Датасет находится в:", RAW_DIR)