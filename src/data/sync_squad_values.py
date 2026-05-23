import os
import pickle
import pandas as pd
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.features import clean_team_name

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
SQUADS_CSV = os.path.join(DATA_DIR, "national_teams_squads.csv")
TEAM_VALUES_CSV = os.path.join(DATA_DIR, "squad_values.csv")
MODEL_PKL = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models_fit", "dixon_coles_fit.pkl"))

def format_value_text(val_eur):
    """Formats float value back to Transfermarkt style string."""
    if val_eur >= 1_000_000_000.0:
        return f"€{val_eur / 1_000_000_000.0:.2f}bn"
    elif val_eur >= 1_000_000.0:
        return f"€{val_eur / 1_000_000.0:.2f}m"
    elif val_eur >= 1_000.0:
        return f"€{val_eur / 1_000.0:.0f}k"
    else:
        return f"€{val_eur:.0f}"

def sync_squads():
    print("=" * 60)
    print("SYNCHRONIZING PLAYER ROSTER CHANGES TO PREDICTION ENGINE")
    print("=" * 60)
    
    if not os.path.exists(SQUADS_CSV):
        print(f"Error: {SQUADS_CSV} does not exist.")
        return
        
    # 1. Load player squads and group by team
    df_players = pd.read_csv(SQUADS_CSV)
    df_players['clean_team'] = df_players['team'].apply(clean_team_name)
    
    # Calculate sum of player values for each team
    team_sums = df_players.groupby('clean_team')['market_value_eur'].sum().to_dict()
    print(f"Calculated player value sums for {len(team_sums)} national teams.")
    
    # 2. Update squad_values.csv
    df_teams = pd.read_csv(TEAM_VALUES_CSV)
    df_teams['clean_team'] = df_teams['team'].apply(clean_team_name)
    
    updated_count = 0
    for idx, row in df_teams.iterrows():
        t_clean = row['clean_team']
        if t_clean in team_sums:
            new_val = float(team_sums[t_clean])
            if row['market_value_eur'] != new_val:
                df_teams.at[idx, 'market_value_eur'] = new_val
                df_teams.at[idx, 'market_value_text'] = format_value_text(new_val)
                updated_count += 1
                
    # Save back updated squad_values.csv (removing the temporary clean_team column)
    df_teams.drop(columns=['clean_team']).to_csv(TEAM_VALUES_CSV, index=False)
    print(f"Updated {updated_count} team valuations in {TEAM_VALUES_CSV}.")
    
    # 3. Synchronize with the fit model pickle file
    if os.path.exists(MODEL_PKL):
        with open(MODEL_PKL, 'rb') as f:
            data = pickle.load(f)
            
        pkl_updates = 0
        for team, cov in data['latest_covariates'].items():
            t_clean = clean_team_name(team)
            if t_clean in team_sums:
                new_val = float(team_sums[t_clean])
                if cov['squad_value'] != new_val:
                    cov['squad_value'] = new_val
                    pkl_updates += 1
                    
        with open(MODEL_PKL, 'wb') as f:
            pickle.dump(data, f)
            
        print(f"Synchronized {pkl_updates} team squad values inside Dixon-Coles model fit pickle.")
    else:
        print("Warning: Model pickle file not found. Run training or fit script first.")
        
    print("\nSync completed successfully! You can now run 'python src/simulation/generate_predictions.py' to update predictions.")

if __name__ == "__main__":
    sync_squads()
