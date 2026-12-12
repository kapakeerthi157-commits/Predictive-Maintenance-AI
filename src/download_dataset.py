"""Download the public UCI AI4I 2020 dataset ZIP and extract its CSV."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "dataset" / "ai4i2020.csv"
URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"

def main():
    print("Downloading AI4I 2020 dataset from UCI...")
    with urlopen(URL, timeout=45) as response:
        data = response.read()
    with ZipFile(BytesIO(data)) as archive:
        csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError("No CSV file was found inside the downloaded UCI archive.")
        # The official archive contains one main dataset CSV.
        chosen = next((n for n in csv_names if "ai4i" in n.lower()), csv_names[0])
        DEST.write_bytes(archive.read(chosen))
    print(f"Dataset saved to: {DEST}")

if __name__ == "__main__":
    main()
