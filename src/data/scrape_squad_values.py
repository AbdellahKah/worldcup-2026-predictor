import os
import time
import pandas as pd
import requests
from bs4 import BeautifulSoup

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
OUTPUT_CSV = os.path.join(DATA_DIR, "squad_values.csv")

def parse_market_value(val_str):
    """
    Parses Transfermarkt market value strings into floats (in Euros).
    Example:
        - "€1.62bn" -> 1620000000.0
        - "€968.50m" -> 968500000.0
        - "€50k" -> 50000.0
    """
    val_str = val_str.replace("€", "").strip()
    if not val_str or val_str == "-" or val_str == "Unknown":
        return 1_000_000.0  # Default baseline for low-value teams
        
    try:
        if "bn" in val_str:
            num = float(val_str.replace("bn", ""))
            return num * 1_000_000_000.0
        elif "m" in val_str:
            num = float(val_str.replace("m", ""))
            return num * 1_000_000.0
        elif "k" in val_str:
            num = float(val_str.replace("k", ""))
            return num * 1_000.0
        else:
            return float(val_str)
    except Exception as e:
        print(f"Error parsing value '{val_str}': {e}")
        return 1_000_000.0

def scrape_squad_values(pages=6):
    """Scrapes national team market values from Transfermarkt."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    squad_data = []
    
    for page in range(1, pages + 1):
        url = f"https://www.transfermarkt.com/vereins-statistik/wertvollstenationalmannschaften/marktwertetop?page={page}"
        print(f"Scraping page {page} of {pages}: {url}...")
        
        try:
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code != 200:
                print(f"Failed to fetch page {page}. Status: {response.status_code}")
                continue
                
            soup = BeautifulSoup(response.text, 'html.parser')
            table = soup.find('table', {'class': 'items'})
            
            if not table:
                print(f"Could not find table on page {page}")
                continue
                
            rows = table.find('tbody').find_all('tr', recursive=False)
            print(f"Found {len(rows)} teams on page {page}.")
            
            for row in rows:
                team_cell = row.find('td', {'class': 'hauptlink'})
                val_cell = row.find('td', {'class': 'rechts'})
                
                if team_cell and val_cell:
                    team_name = team_cell.text.strip()
                    val_text = val_cell.text.strip()
                    val_float = parse_market_value(val_text)
                    
                    squad_data.append({
                        "team": team_name,
                        "market_value_text": val_text,
                        "market_value_eur": val_float
                    })
                    
        except Exception as e:
            print(f"Error on page {page}: {e}")
            
        # Politeness delay
        time.sleep(1.5)
        
    df = pd.DataFrame(squad_data)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Successfully scraped {len(df)} national teams. Saved to {OUTPUT_CSV}")
    return df

if __name__ == "__main__":
    scrape_squad_values()
