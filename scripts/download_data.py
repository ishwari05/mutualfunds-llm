import requests
from pathlib import Path

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "amfi_mutual_fund_basics.html": "https://www.amfiindia.com/investor-corner/knowledge-center",
    "sebi_investor_charter.html": "https://www.sebi.gov.in/sebi_data/commondocs/nov-2021/InvestorCharterMutualFunds_p.pdf",
}

def download_file(filename: str, url: str):
    response = requests.get(url, timeout=20)
    response.raise_for_status()

    path = RAW_DIR / filename
    path.write_bytes(response.content)

    print(f"Downloaded: {path}")

def main():
    for filename, url in URLS.items():
        download_file(filename, url)

if __name__ == "__main__":
    main()