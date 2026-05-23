import os
import re
import unicodedata
import pandas as pd
import sys
import glob

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.features import clean_team_name

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
SQUADS_CSV = os.path.join(DATA_DIR, "national_teams_squads.csv")

def normalize_name(name):
    """Normalize names to lowercase, ascii-only, alphanumeric characters for matching."""
    if not name:
        return ""
    name = name.strip().lower()
    # Remove accents
    name = "".join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    # Replace common abbreviations or dots
    name = name.replace(".", "")
    # Keep only letters, digits, and spaces
    name = re.sub(r'[^a-z0-9\s]', '', name)
    # Collapse multiple spaces
    name = re.sub(r'\s+', ' ', name)
    return name.strip()

def clean_markdown_links(s):
    """Replaces markdown links [text](url) with just text."""
    while True:
        new_s = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', s)
        if new_s == s:
            break
        s = new_s
    return s

def find_espn_content_file():
    """Locate the saved content.md file from the browser / HTTP read step."""
    # Look for content.md inside the App Data Directory or steps directory
    possibilities = [
        "/home/abdullahkah/.gemini/antigravity/brain/0d733e82-be74-475e-b532-f75f7c0b7a48/.system_generated/steps/915/content.md"
    ]
    for p in possibilities:
        if os.path.exists(p):
            return p
            
    # Fallback: search recursively
    found = glob.glob("/home/abdullahkah/.gemini/antigravity/**/content.md", recursive=True)
    if found:
        return found[0]
        
    return None

def parse_espn_squads(file_path):
    """Parses ESPN squads from the markdown file."""
    print(f"Parsing ESPN squads from: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    team_heading_pat = re.compile(r'(?:##\s*)?\[([^\]]+)\]\((https?://(?:www\.)?espn\.com/soccer/team[^\)]*)\)')
    
    lines = text.split("\n")
    current_team = None
    squads = {}
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        m = team_heading_pat.match(line)
        if m:
            current_team = clean_team_name(m.group(1).strip())
            squads[current_team] = {
                "Goalkeepers": [],
                "Defenders": [],
                "Midfielders": [],
                "Forwards": []
            }
            continue
            
        if current_team:
            pos = None
            for p in ["Goalkeepers", "Defenders", "Midfielders", "Forwards"]:
                if line.startswith(f"{p}:"):
                    pos = p
                    break
                    
            if pos:
                player_list_str = line[len(pos)+1:].strip()
                if not player_list_str:
                    continue
                    
                cleaned_str = clean_markdown_links(player_list_str)
                
                # Split players by comma (taking care of parentheses)
                parts = []
                current_part = []
                paren_count = 0
                for char in cleaned_str:
                    if char == '(':
                        paren_count += 1
                    elif char == ')':
                        paren_count -= 1
                    elif char == ',' and paren_count == 0:
                        parts.append("".join(current_part).strip())
                        current_part = []
                        continue
                    current_part.append(char)
                if current_part:
                    parts.append("".join(current_part).strip())
                    
                for p_str in parts:
                    if not p_str:
                        continue
                    m_player = re.match(r'^([^(]+?)(?:\s*\(([^)]+)\))?$', p_str)
                    if m_player:
                        name = m_player.group(1).strip()
                        club = m_player.group(2).strip() if m_player.group(2) else "Unknown"
                        squads[current_team][pos].append((name, club))
                    else:
                        squads[current_team][pos].append((p_str, "Unknown"))
                        
    return squads

def get_position_category(tm_pos):
    """Maps Transfermarkt detailed positions to ESPN's 4 main categories."""
    tm_pos = str(tm_pos).lower()
    if 'goalkeeper' in tm_pos:
        return 'Goalkeepers'
    elif any(k in tm_pos for k in ['back', 'defender', 'stopper']):
        return 'Defenders'
    elif any(k in tm_pos for k in ['midfield', 'winger', 'midfielder']):
        # Note: Transfermarkt classifies wingers sometimes under Midfield or Attack.
        # Let's group midfielders here.
        return 'Midfielders'
    else:
        return 'Forwards'

def main():
    print("=" * 60)
    print("SCRAPING AND SYNCING SQUADS FROM ESPN")
    print("=" * 60)
    
    file_path = find_espn_content_file()
    if not file_path:
        print("Error: Could not locate content.md.")
        return
        
    # 1. Parse the ESPN squads
    espn_squads = parse_espn_squads(file_path)
    print(f"Parsed squads for {len(espn_squads)} teams from ESPN.")
    
    # 2. Load the existing Transfermarkt database
    if not os.path.exists(SQUADS_CSV):
        print(f"Error: {SQUADS_CSV} does not exist. Run scrape_player_squads.py first.")
        return
        
    df_tm = pd.read_csv(SQUADS_CSV)
    df_tm['clean_team'] = df_tm['team'].apply(clean_team_name)
    df_tm['norm_name'] = df_tm['player_name'].apply(normalize_name)
    
    # Group TM players for quick lookup and average calculation
    tm_by_team = {}
    for team, group in df_tm.groupby('clean_team'):
        players_dict = {}
        for _, row in group.iterrows():
            players_dict[row['norm_name']] = {
                'player_name': row['player_name'],
                'market_value_eur': float(row['market_value_eur']),
                'market_value_text': row['market_value_text'],
                'position': row['position'],
                'age': row['age']
            }
        
        # Calculate average value by mapped position category
        group_pos = group.copy()
        group_pos['pos_cat'] = group_pos['position'].apply(get_position_category)
        avg_values = group_pos.groupby('pos_cat')['market_value_eur'].mean().to_dict()
        
        tm_by_team[team] = {
            'players': players_dict,
            'avg_values': avg_values,
            'all_players_list': list(players_dict.values())
        }
        
    # 3. Build updated rosters list
    updated_players = []
    
    # Track which qualified teams we updated from ESPN
    espn_updated_teams = []
    
    for team in sorted(tm_by_team.keys()):
        # Check if ESPN has a non-empty roster for this team
        has_espn_roster = False
        if team in espn_squads:
            total_espn_players = sum(len(lst) for lst in espn_squads[team].values())
            if total_espn_players > 0:
                has_espn_roster = True
                
        if has_espn_roster:
            print(f"Updating {team} roster using ESPN list ({total_espn_players} players)...")
            espn_updated_teams.append(team)
            
            # Map ESPN positions to national_teams_squads format
            for espn_pos, players in espn_squads[team].items():
                for p_name, p_club in players:
                    norm_espn_name = normalize_name(p_name)
                    
                    # Try matching the player in TM data
                    matched = None
                    tm_data = tm_by_team[team]
                    
                    # Try 1: Exact normalized name match
                    if norm_espn_name in tm_data['players']:
                        matched = tm_data['players'][norm_espn_name]
                    else:
                        # Try 2: Substring matching or last name matching
                        for tm_norm_name, details in tm_data['players'].items():
                            if (norm_espn_name in tm_norm_name) or (tm_norm_name in norm_espn_name):
                                matched = details
                                break
                                
                        if not matched:
                            # Try 3: Last name match
                            espn_words = norm_espn_name.split()
                            if len(espn_words) >= 1:
                                espn_last = espn_words[-1]
                                for tm_norm_name, details in tm_data['players'].items():
                                    tm_words = tm_norm_name.split()
                                    if tm_words and tm_words[-1] == espn_last:
                                        matched = details
                                        break
                                        
                    # Extract or compute values
                    if matched:
                        market_val_eur = matched['market_value_eur']
                        market_val_text = matched['market_value_text']
                        age = matched['age']
                        # Standardize position name from TM
                        pos_name = matched['position']
                    else:
                        # Fallback to position average
                        avg_val = tm_data['avg_values'].get(espn_pos, 500_000.0)
                        market_val_eur = avg_val
                        # Format text value
                        if avg_val >= 1_000_000.0:
                            market_val_text = f"€{avg_val / 1_000_000.0:.2f}m"
                        else:
                            market_val_text = f"€{avg_val / 1_000.0:.0f}k"
                        age = "Unknown"
                        # Use singular position name matching ESPN category
                        pos_name = espn_pos[:-1] if espn_pos.endswith('s') else espn_pos
                        
                    updated_players.append({
                        "team": team,
                        "player_name": p_name,
                        "position": pos_name,
                        "age": age,
                        "club": p_club,
                        "market_value_text": market_val_text,
                        "market_value_eur": market_val_eur
                    })
        else:
            # No ESPN squad announced yet - retain Transfermarkt fallback list
            # We must load them exactly as they are in the Transfermarkt file
            for tm_norm_name, details in tm_by_team[team]['players'].items():
                updated_players.append({
                    "team": team,
                    "player_name": details['player_name'],
                    "position": details['position'],
                    "age": details['age'],
                    "club": df_tm[(df_tm['clean_team'] == team) & (df_tm['norm_name'] == tm_norm_name)]['club'].values[0],
                    "market_value_text": details['market_value_text'],
                    "market_value_eur": details['market_value_eur']
                })
                
    # 4. Save back to national_teams_squads.csv
    df_new = pd.DataFrame(updated_players)
    df_new.to_csv(SQUADS_CSV, index=False)
    print(f"\nSaved {len(df_new)} players to {SQUADS_CSV}.")
    print(f"Updated {len(espn_updated_teams)} squads from ESPN: {sorted(espn_updated_teams)}")
    print(f"Retained Transfermarkt fallbacks for {48 - len(espn_updated_teams)} squads.")

if __name__ == "__main__":
    main()
