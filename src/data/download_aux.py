import os
import pandas as pd

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
URL_2018 = "https://raw.githubusercontent.com/KaitaiD/Man-of-the-Match-FIFA-2018/master/FIFA%202018%20Statistics.csv"
URL_2022 = "https://raw.githubusercontent.com/shreeparab1890/Fifa-WC-2022-Qatar-Data-Analysis-EDA/main/Fifa_WC_2022_Match_data.csv"

def download_aux_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print("Downloading 2018 World Cup match stats...")
    df_2018 = pd.read_csv(URL_2018)
    path_2018 = os.path.join(DATA_DIR, "wc2018_stats.csv")
    df_2018.to_csv(path_2018, index=False)
    print(f"Saved 2018 stats to {path_2018}")
    
    print("Downloading 2022 World Cup match stats...")
    try:
        df_2022 = pd.read_csv(URL_2022, encoding='utf-8')
    except UnicodeDecodeError:
        df_2022 = pd.read_csv(URL_2022, encoding='latin1')
    path_2022 = os.path.join(DATA_DIR, "wc2022_stats.csv")
    df_2022.to_csv(path_2022, index=False)
    print(f"Saved 2022 stats to {path_2022}")
    
    print("Auxiliary data download complete.")

if __name__ == "__main__":
    download_aux_data()
