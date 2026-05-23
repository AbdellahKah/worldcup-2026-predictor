import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
RESULTS_ELO_CSV = os.path.join(DATA_DIR, "results_with_elo.csv")
SQUAD_VALUES_CSV = os.path.join(DATA_DIR, "squad_values.csv")
OUTPUT_FEATURES_CSV = os.path.join(DATA_DIR, "training_features.csv")

# Standardized team name mapping
TEAM_NAME_MAP = {
    # Transfermarkt -> Standard (which matches Kaggle results)
    "United States": "United States",
    "USA": "United States",
    "US Virgin Islands": "United States Virgin Islands",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Turkiye": "Turkey",
    "Türkiye": "Turkey",
    "Democratic Republic of the Congo": "DR Congo",
    "Congo DR": "DR Congo",
    "Ivory Coast": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Korea, South": "South Korea",
    "Korea, North": "North Korea",
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "Iran": "Iran",
    "IR Iran": "Iran",
    "Cape Verde": "Cabo Verde",
    "Czechia": "Czech Republic",
    "Czech Republic": "Czech Republic",
    "St. Kitts & Nevis": "Saint Kitts and Nevis",
    "St. Lucia": "Saint Lucia",
    "St. Vincent": "Saint Vincent and the Grenadines",
    "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines",
    "Curacao": "Curaçao",
    "Sao Tome and Principe": "São Tomé and Príncipe",
    "Macau": "Macao",
    "Syrian Arab Republic": "Syria",
    "Vietnam": "Vietnam",
    "Viet Nam": "Vietnam",
    "Palestine": "Palestine",
    "State of Palestine": "Palestine",
    "East Timor": "Timor-Leste",
    "Brunei Darussalam": "Brunei",
    "Republic of Ireland": "Republic of Ireland",
    "Northern Ireland": "Northern Ireland",
    "Bolivia (Plurinational State of)": "Bolivia",
    "Venezuela (Bolivarian Republic of)": "Venezuela",
    "China PR": "China PR",
    "China": "China PR",
    "Chinese Taipei": "Taiwan",
}

# 2026 World Cup Host Stadium Altitudes (in meters)
WC_ALTITUDES = {
    "Estadio Azteca": 2240,
    "Estadio Akron": 1566,
    "Guadalajara": 1566,
    "Mexico City": 2240,
    "Estadio BBVA": 660,
    "Monterrey": 660,
    "Mercedes-Benz Stadium": 316,
    "Atlanta": 316,
    "Arrowhead Stadium": 278,
    "Kansas City": 278,
    "AT&T Stadium": 184,
    "Arlington": 184,
    "Dallas": 184,
    "Gillette Stadium": 90,
    "Foxborough": 90,
    "Boston": 90,
    "BMO Field": 76,
    "Toronto": 76,
    "SoFi Stadium": 42,
    "Inglewood": 42,
    "Los Angeles": 42,
    "NRG Stadium": 23,
    "Houston": 23,
    "Levi's Stadium": 15,
    "Santa Clara": 15,
    "San Francisco": 15,
    "Hard Rock Stadium": 3,
    "Miami": 3,
    "MetLife Stadium": 3,
    "East Rutherford": 3,
    "New York": 3,
    "Lincoln Financial Field": 3,
    "Philadelphia": 3,
    "Lumen Field": 3,
    "Seattle": 3,
    "BC Place": 3,
    "Vancouver": 3
}

def clean_team_name(name):
    """Clean and standardize team names to prevent mismatching."""
    if not isinstance(name, str):
        return name
    name = name.strip()
    return TEAM_NAME_MAP.get(name, name)

def get_altitude(city, country):
    """Resolves altitude of a match venue. Default to 0 (sea level) for non-WC matches."""
    # Check if host city matches WC host list
    for key, alt in WC_ALTITUDES.items():
        if key.lower() in str(city).lower():
            return alt
    return 0

def build_features():
    """Generates the training feature set by merging results, Elo, squad values, and computing rest days."""
    print("Loading datasets...")
    df_results = pd.read_csv(RESULTS_ELO_CSV)
    df_squads = pd.read_csv(SQUAD_VALUES_CSV)
    
    # Standardize names
    df_results['home_team'] = df_results['home_team'].apply(clean_team_name)
    df_results['away_team'] = df_results['away_team'].apply(clean_team_name)
    df_squads['team'] = df_squads['team'].apply(clean_team_name)
    
    # Create squad value dictionary for quick mapping
    squad_val_dict = dict(zip(df_squads['team'], df_squads['market_value_eur']))
    
    # Map squad values
    df_results['home_squad_value'] = df_results['home_team'].map(squad_val_dict).fillna(1_000_000.0)
    df_results['away_squad_value'] = df_results['away_team'].map(squad_val_dict).fillna(1_000_000.0)
    
    # Sort chronologically to calculate rest days
    df_results['date'] = pd.to_datetime(df_results['date'])
    df_results = df_results.sort_values('date').reset_index(drop=True)
    
    print("Calculating rolling rest days...")
    # Track previous match date for each team
    last_match_date = {}
    
    home_rest_days = []
    away_rest_days = []
    
    for idx, row in df_results.iterrows():
        home_team = row['home_team']
        away_team = row['away_team']
        current_date = row['date']
        
        # Calculate rest days for home team
        if home_team in last_match_date:
            days = (current_date - last_match_date[home_team]).days
            home_rest_days.append(min(days, 30))  # Cap at 30 days
        else:
            home_rest_days.append(30)  # Default if no previous match in database
            
        # Calculate rest days for away team
        if away_team in last_match_date:
            days = (current_date - last_match_date[away_team]).days
            away_rest_days.append(min(days, 30))
        else:
            away_rest_days.append(30)
            
        # Update match dates
        last_match_date[home_team] = current_date
        last_match_date[away_team] = current_date
        
    df_results['home_rest_days'] = home_rest_days
    df_results['away_rest_days'] = away_rest_days
    
    print("Mapping altitudes...")
    df_results['altitude'] = df_results.apply(lambda r: get_altitude(r['city'], r['country']), axis=1)
    
    # Save the training features
    df_results.to_csv(OUTPUT_FEATURES_CSV, index=False)
    print(f"Features created successfully. Saved {len(df_results)} rows to {OUTPUT_FEATURES_CSV}")

if __name__ == "__main__":
    build_features()
