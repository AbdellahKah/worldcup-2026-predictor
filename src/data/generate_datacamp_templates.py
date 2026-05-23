import os
import json
import pandas as pd
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from simulation.schedule import (
    GROUP_STAGE_SCHEDULE,
    ROUND_OF_32_BRACKET,
    ROUND_OF_16_BRACKET,
    QUARTER_FINALS_BRACKET,
    SEMI_FINALS_BRACKET,
)

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))

def generate_templates():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # 1. Load teams data to resolve team names for group stage
    teams_path = os.path.join(DATA_DIR, "wc_2026_teams.json")
    with open(teams_path, 'r') as f:
        teams_data = json.load(f)
    groups = teams_data["groups"]
    
    # Generate group_fixtures.csv
    group_rows = []
    for match_num, (group_letter, match_day, city_name, home_pos, away_pos) in GROUP_STAGE_SCHEDULE.items():
        group_teams = groups[group_letter]
        home_team = group_teams[home_pos - 1]["name"]
        away_team = group_teams[away_pos - 1]["name"]
        
        # Build date
        dummy_date = f"2026-06-{10 + match_day:02d}"
        
        group_rows.append({
            "match_id": match_num,
            "group": group_letter,
            "home_team": home_team,
            "away_team": away_team,
            "date": dummy_date,
            "venue": city_name
        })
        
    df_group = pd.DataFrame(group_rows)
    path_group = os.path.join(DATA_DIR, "group_fixtures.csv")
    df_group.to_csv(path_group, index=False)
    print(f"Saved group fixtures to {path_group}")
    
    # Generate knockout_slots.csv
    ko_rows = []
    
    # Helper to parse source string
    def parse_source(src):
        if src.startswith("1"):
            return f"Winner Group {src[1]}"
        elif src.startswith("2"):
            return f"Runner-up Group {src[1]}"
        elif src.startswith("3"):
            return f"3rd Group {src[1:]}"
        return src

    # Round of 32
    for m_id in sorted(ROUND_OF_32_BRACKET.keys()):
        city, p_type, src1, src2 = ROUND_OF_32_BRACKET[m_id]
        ko_rows.append({
            "match_id": m_id,
            "round": "Round of 32",
            "multiplier": 1,
            "slot_home": parse_source(src1),
            "slot_away": parse_source(src2)
        })
        
    # Round of 16
    for m_id in sorted(ROUND_OF_16_BRACKET.keys()):
        city, m1, m2 = ROUND_OF_16_BRACKET[m_id]
        ko_rows.append({
            "match_id": m_id,
            "round": "Round of 16",
            "multiplier": 2,
            "slot_home": f"Winner Match {m1}",
            "slot_away": f"Winner Match {m2}"
        })
        
    # Quarter-finals
    for m_id in sorted(QUARTER_FINALS_BRACKET.keys()):
        city, m1, m2 = QUARTER_FINALS_BRACKET[m_id]
        ko_rows.append({
            "match_id": m_id,
            "round": "Quarter-final",
            "multiplier": 4,
            "slot_home": f"Winner Match {m1}",
            "slot_away": f"Winner Match {m2}"
        })
        
    # Semi-finals
    for m_id in sorted(SEMI_FINALS_BRACKET.keys()):
        city, m1, m2 = SEMI_FINALS_BRACKET[m_id]
        ko_rows.append({
            "match_id": m_id,
            "round": "Semi-final",
            "multiplier": 8,
            "slot_home": f"Winner Match {m1}",
            "slot_away": f"Winner Match {m2}"
        })
        
    # Third-place play-off
    ko_rows.append({
        "match_id": 103,
        "round": "Third-place play-off",
        "multiplier": 16,
        "slot_home": "Loser Match 101",
        "slot_away": "Loser Match 102"
    })
    
    # Final
    ko_rows.append({
        "match_id": 104,
        "round": "Final",
        "multiplier": 16,
        "slot_home": "Winner Match 101",
        "slot_away": "Winner Match 102"
    })
    
    df_ko = pd.DataFrame(ko_rows)
    path_ko = os.path.join(DATA_DIR, "knockout_slots.csv")
    df_ko.to_csv(path_ko, index=False)
    print(f"Saved knockout slots to {path_ko}")

if __name__ == "__main__":
    generate_templates()
