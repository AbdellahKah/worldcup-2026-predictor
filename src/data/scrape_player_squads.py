import os
import time
import json
import pandas as pd
import requests
from bs4 import BeautifulSoup
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.features import clean_team_name

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
OUTPUT_CSV = os.path.join(DATA_DIR, "national_teams_squads.csv")
TEAMS_JSON = os.path.join(DATA_DIR, "wc_2026_teams.json")

def parse_market_value(val_str):
    """Parses Transfermarkt market value strings into floats (in Euros)."""
    val_str = val_str.replace("€", "").strip()
    if not val_str or val_str == "-" or val_str == "Unknown":
        return 0.0
        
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
    except Exception:
        return 0.0

def scrape_all_player_squads():
    print("=" * 60)
    print("SCRAPING 2026 WORLD CUP PLAYER SQUAD ROSTERS")
    print("=" * 60)
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    # 1. Load the 48 qualified teams
    with open(TEAMS_JSON, "r") as f:
        teams_data = json.load(f)
    
    qualified_teams = []
    for g_name, t_list in teams_data["groups"].items():
        for t in t_list:
            qualified_teams.append(clean_team_name(t["name"]))
            
    print(f"Loaded {len(qualified_teams)} qualified teams: {sorted(qualified_teams)}")
    
    # 2. Scrape ranking list to build name -> URL map
    print("\nScraping Transfermarkt ranking list to find team profile URLs...")
    team_url_map = {}
    
    for page in range(1, 7):
        url = f"https://www.transfermarkt.com/vereins-statistik/wertvollstenationalmannschaften/marktwertetop?page={page}"
        try:
            res = requests.get(url, headers=headers, timeout=15)
            if res.status_code != 200:
                print(f"Failed to fetch page {page}. Status: {res.status_code}")
                continue
                
            soup = BeautifulSoup(res.text, "html.parser")
            table = soup.find("table", {"class": "items"})
            if not table:
                continue
                
            tbody = table.find("tbody")
            rows = tbody.find_all("tr", recursive=False)
            
            for row in rows:
                team_cell = row.find("td", {"class": "hauptlink"})
                if team_cell:
                    a_tag = team_cell.find("a")
                    if a_tag:
                        t_name = clean_team_name(a_tag.text.strip())
                        href = a_tag.get("href")
                        # e.g., /spain/startseite/verein/3375
                        team_url_map[t_name] = href
                        
        except Exception as e:
            print(f"Error scraping ranking page {page}: {e}")
        time.sleep(1.0)
        
    print(f"Mapped profile URLs for {len(team_url_map)} national teams.")
    
    # 3. For each qualified team, scrape the player rosters
    all_players = []
    missing_teams = []
    
    for idx, team in enumerate(sorted(qualified_teams)):
        print(f"\n[{idx+1}/{len(qualified_teams)}] Processing {team}...")
        
        # Get URL
        href = team_url_map.get(team)
        if not href:
            print(f"⚠️ Warning: Could not find Transfermarkt URL for team: {team}")
            missing_teams.append(team)
            continue
            
        squad_url = f"https://www.transfermarkt.com{href.replace('/startseite/', '/kader/')}"
        print(f"Squad URL: {squad_url}")
        
        try:
            res = requests.get(squad_url, headers=headers, timeout=15)
            if res.status_code != 200:
                print(f"⚠️ Failed to load squad page for {team}. Status: {res.status_code}")
                missing_teams.append(team)
                continue
                
            soup = BeautifulSoup(res.text, "html.parser")
            table = soup.find("table", {"class": "items"})
            if not table:
                print(f"⚠️ Could not find squad table for {team}")
                missing_teams.append(team)
                continue
                
            tbody = table.find("tbody")
            rows = tbody.find_all("tr", recursive=False)
            print(f"Found {len(rows)} squad player rows.")
            
            for row in rows:
                tds = row.find_all("td", recursive=False)
                if len(tds) < 5:
                    continue
                    
                # Parse column 1: Name and Position
                col1_text = tds[1].text.strip()
                lines = [l.strip() for l in col1_text.split("\n") if l.strip()]
                
                name = lines[0] if len(lines) > 0 else "Unknown"
                position = lines[1] if len(lines) > 1 else "Unknown"
                
                # Age
                age = tds[2].text.strip()
                
                # Club
                club_link = tds[3].find("a")
                club = club_link.get("title") if club_link else "Unknown"
                if club == "Unknown":
                    club_img = tds[3].find("img")
                    club = club_img.get("alt") if club_img else "Unknown"
                    
                # Market Value
                val_cell = tds[4]
                val_text = val_cell.text.strip() if val_cell else ""
                val_eur = parse_market_value(val_text)
                
                all_players.append({
                    "team": team,
                    "player_name": name,
                    "position": position,
                    "age": age,
                    "club": club,
                    "market_value_text": val_text,
                    "market_value_eur": val_eur
                })
                
        except Exception as e:
            print(f"⚠️ Error scraping squad for {team}: {e}")
            missing_teams.append(team)
            
        time.sleep(1.5)  # Politeness delay
        
    # Write to CSV
    if all_players:
        df = pd.DataFrame(all_players)
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"\nSuccessfully scraped {len(df)} players. Saved to {OUTPUT_CSV}")
    else:
        print("\n⚠️ No player rosters were scraped.")
        
    if missing_teams:
        print(f"\n⚠️ Missing teams: {missing_teams}")
    else:
        print("\nAll 48 teams processed successfully!")

if __name__ == "__main__":
    scrape_all_player_squads()
