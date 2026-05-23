import pandas as pd
import os

DATA_DIR = "/home/abdullahkah/worldcup-2026-predictor/data"
df = pd.read_csv(os.path.join(DATA_DIR, "results_with_elo.csv"))

# Standardize names
from features import clean_team_name
df['home_team'] = df['home_team'].apply(clean_team_name)
df['away_team'] = df['away_team'].apply(clean_team_name)

# Filter Canada matches
canada_matches = df[(df['home_team'] == 'Canada') | (df['away_team'] == 'Canada')].copy()
canada_matches['date'] = pd.to_datetime(canada_matches['date'])
canada_matches = canada_matches.sort_values('date')

print(f"Total Canada matches: {len(canada_matches)}")
print("\nLast 25 Canada matches in training data:")
cols = ['date', 'home_team', 'away_team', 'home_score', 'away_score', 'home_elo', 'away_elo', 'tournament']
print(canada_matches[cols].tail(25))

