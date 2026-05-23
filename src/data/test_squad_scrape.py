import requests
from bs4 import BeautifulSoup
import time

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# Let's test with Spain (verein 3375)
url = "https://www.transfermarkt.com/spain/kader/verein/3375"
print(f"Fetching {url}...")

try:
    res = requests.get(url, headers=headers, timeout=15)
    print(f"Status Code: {res.status_code}")
    
    soup = BeautifulSoup(res.text, "html.parser")
    
    # Find the table
    table = soup.find("table", {"class": "items"})
    if not table:
        print("Could not find table with class 'items'")
        # Print a bit of the body to see what happened
        print(soup.body.text[:500] if soup.body else "No body found")
    else:
        tbody = table.find("tbody")
        rows = tbody.find_all("tr", recursive=False)
        print(f"Found {len(rows)} raw rows in tbody.")
        
        # Let's inspect a few rows
        for idx, row in enumerate(rows[:5]):
            # print(f"\n--- ROW {idx} ---")
            # print(row.prettify()[:1000])
            
            # Let's try to extract player name, position, age, club, and value
            # Player link
            player_link = row.find("a", {"class": "spielprofil_tooltip"})
            if player_link:
                name = player_link.text.strip()
            else:
                name = "Unknown"
                
            # Market value
            val_cell = row.find("td", {"class": "rechts hauptlink"})
            value = val_cell.text.strip() if val_cell else "Unknown"
            
            # Position
            # Usually Transfermarkt has a sub-table for the player name and position in the first cell
            # Let's see if we can find the position text
            pos_cell = row.find("td", {"class": "hauptlink"})
            # Often there is a table within the td:
            # <tr><td>...</td><td class="hauptlink"><table><tr><td><a class="spielprofil_tooltip">Name</a></td></tr><tr><td>Position</td></tr>...
            pos_text = "Unknown"
            if row.find("table", {"class": "inline-table"}):
                inline_table = row.find("table", {"class": "inline-table"})
                inline_rows = inline_table.find_all("tr")
                if len(inline_rows) > 1:
                    pos_text = inline_rows[1].text.strip()
            
            # Age
            # Usually there is a cell with age or date of birth
            # Let's see all td cells
            tds = row.find_all("td", recursive=False)
            if idx == 0 and len(tds) > 3:
                print("--- CLUB COLUMN PRETTIFIED ---")
                print(tds[3].prettify()[:1000])
            td_texts = [td.text.strip() for td in tds]
            print(f"Row {idx}: Name={name} | Pos={pos_text} | Value={value} | TDs={td_texts}")
            
except Exception as e:
    print(f"Error occurred: {e}")
