import os
import pandas as pd
import numpy as np
from datetime import datetime

# Setup paths
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
SHOOTOUTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"

# Tournament K-factor mapping based on official World Football Elo guidelines
TOURNAMENT_K_MAPPING = {
    "FIFA World Cup": 60,
    "FIFA Confederations Cup": 50,
    "UEFA Euro": 50,
    "Copa América": 50,
    "AFC Asian Cup": 50,
    "African Cup of Nations": 50,
    "CONCACAF Championship": 50,
    "CONCACAF Gold Cup": 50,
    "OFC Nations Cup": 50,
    "FIFA World Cup qualification": 40,
    "UEFA Euro qualification": 40,
    "Copa América qualification": 40,
    "AFC Asian Cup qualification": 40,
    "African Cup of Nations qualification": 40,
    "CONCACAF Championship qualification": 40,
    "UEFA Nations League": 40,
    "CONCACAF Nations League": 40,
    "AFC Nations League": 40,
    "Friendly": 20
}

def get_k_factor(tournament):
    """Returns the Elo K-factor for a given tournament type."""
    # Check exact match
    if tournament in TOURNAMENT_K_MAPPING:
        return TOURNAMENT_K_MAPPING[tournament]
    # Check substring matches for qualifiers/championships
    for key, k in TOURNAMENT_K_MAPPING.items():
        if key in tournament:
            return k
    # Default: official friendly tournaments get 30, unknown gets 20
    if "qualification" in tournament.lower() or "qualifying" in tournament.lower():
        return 40
    elif "cup" in tournament.lower() or "championship" in tournament.lower() or "nations" in tournament.lower():
        return 30
    return 20

def get_gd_multiplier(gd):
    """Calculates the Goal Difference multiplier G for the Elo rating update."""
    gd = abs(gd)
    if gd <= 1:
        return 1.0
    elif gd == 2:
        return 1.5
    elif gd == 3:
        return 1.75
    else:
        return 1.75 + (gd - 3) / 8.0

def calculate_elo_history(df):
    """
    Computes Elo ratings chronologically for all matches in the dataset.
    Returns:
        - elo_history: dict mapping team name -> list of tuples (date, rating)
        - df_with_elo: the original match dataframe with pre-match Elo columns added
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # Initialize team ratings at 1500
    current_elos = {}
    elo_history = {}
    
    home_elos_pre = []
    away_elos_pre = []
    
    for idx, row in df.iterrows():
        home_team = row['home_team']
        away_team = row['away_team']
        date_str = row['date'].strftime('%Y-%m-%d')
        
        # Get pre-match ratings
        home_elo = current_elos.get(home_team, 1500.0)
        away_elo = current_elos.get(away_team, 1500.0)
        
        home_elos_pre.append(home_elo)
        away_elos_pre.append(away_elo)
        
        # Determine actual match outcome (S_home, S_away)
        home_goals = row['home_score']
        away_goals = row['away_score']
        
        if pd.isna(home_goals) or pd.isna(away_goals):
            # Skip matches with missing scores
            continue
            
        gd = home_goals - away_goals
        if gd > 0:
            s_home, s_away = 1.0, 0.0
        elif gd < 0:
            s_home, s_away = 0.0, 1.0
        else:
            s_home, s_away = 0.5, 0.5
            
        # Determine home advantage (not neutral)
        is_neutral = row.get('neutral', False)
        home_adv = 100.0 if not is_neutral else 0.0
        
        # Calculate expectations
        dr_home = home_elo - away_elo + home_adv
        dr_away = away_elo - home_elo - home_adv
        
        e_home = 1.0 / (10.0 ** (-dr_home / 400.0) + 1.0)
        e_away = 1.0 / (10.0 ** (-dr_away / 400.0) + 1.0)
        
        # Determine K-factor and goal difference multiplier
        k = get_k_factor(row['tournament'])
        g = get_gd_multiplier(gd)
        
        # Calculate updates
        home_update = k * g * (s_home - e_home)
        away_update = k * g * (s_away - e_away)
        
        # Update ratings
        new_home_elo = home_elo + home_update
        new_away_elo = away_elo + away_update
        
        current_elos[home_team] = new_home_elo
        current_elos[away_team] = new_away_elo
        
        # Record history
        if home_team not in elo_history:
            elo_history[home_team] = [("1872-01-01", 1500.0)]
        if away_team not in elo_history:
            elo_history[away_team] = [("1872-01-01", 1500.0)]
            
        elo_history[home_team].append((date_str, new_home_elo))
        elo_history[away_team].append((date_str, new_away_elo))
        
    df['home_elo'] = home_elos_pre
    df['away_elo'] = away_elos_pre
    
    return elo_history, df

def download_and_process():
    """Downloads files and computes historical Elo."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    results_path = os.path.join(DATA_DIR, "results.csv")
    shootouts_path = os.path.join(DATA_DIR, "shootouts.csv")
    
    print("Downloading match results...")
    df_results = pd.read_csv(RESULTS_URL)
    df_results.to_csv(results_path, index=False)
    
    print("Downloading shootouts...")
    df_shootouts = pd.read_csv(SHOOTOUTS_URL)
    df_shootouts.to_csv(shootouts_path, index=False)
    
    print("Calculating Elo ratings...")
    elo_history, df_with_elo = calculate_elo_history(df_results)
    
    # Save the processed results with pre-match Elo ratings
    processed_results_path = os.path.join(DATA_DIR, "results_with_elo.csv")
    df_with_elo.to_csv(processed_results_path, index=False)
    
    # Save Elo histories for quick lookup
    import json
    elo_history_path = os.path.join(DATA_DIR, "elo_history.json")
    with open(elo_history_path, 'w') as f:
        json.dump(elo_history, f)
        
    print(f"Ingestion complete. Processed {len(df_with_elo)} matches.")
    print(f"Processed results saved to {processed_results_path}")
    print(f"Elo history database saved to {elo_history_path}")

if __name__ == "__main__":
    download_and_process()
