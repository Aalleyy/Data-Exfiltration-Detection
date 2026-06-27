import os
import pandas as pd

def assign_ground_truth_labels(df: pd.DataFrame, insiders_path: str = "DatasetsRaw/r6.2/answers/insiders.csv") -> pd.DataFrame:
    """
    Matches user sessions against CERT r6.2 attack windows and assigns binary threat label (is_insider).
    Implements dynamic interception and override for CDE1846 corrupted date window.
    """
    print(f"Loading threat campaign windows from {insiders_path}...")
    insiders_df = pd.read_csv(insiders_path)
    
    # Filter strictly for r6.2 dataset
    insiders_df['dataset'] = insiders_df['dataset'].astype(str)
    r62_insiders = insiders_df[insiders_df['dataset'] == '6.2'].copy()
    
    threat_windows = {}
    for _, row in r62_insiders.iterrows():
        user = str(row['user']).strip()
        start_dt = pd.to_datetime(row['start'])
        end_dt = pd.to_datetime(row['end'])
        
        # Intercept and fix CDE1846 date corruption per specification
        if user == 'CDE1846':
            print("  Applying CDE1846 date corruption override -> [2011-02-21, 2011-04-25]")
            start_dt = pd.to_datetime("2011-02-21")
            end_dt = pd.to_datetime("2011-04-25")
            
        threat_windows[user] = (start_dt, end_dt)
        
    print(f"  Loaded {len(threat_windows)} malicious campaigns for r6.2.")
    
    # Ensure cal_date is datetime
    df['cal_date_dt'] = pd.to_datetime(df['cal_date'])
    
    labels = []
    for user, dt in zip(df['user'], df['cal_date_dt']):
        if user in threat_windows:
            start_win, end_win = threat_windows[user]
            if start_win <= dt <= end_win:
                labels.append(1.0)
            else:
                labels.append(0.0)
        else:
            labels.append(0.0)
            
    df['is_insider'] = labels
    df.drop(columns=['cal_date_dt'], inplace=True, errors='ignore')
    
    pos_count = int(sum(labels))
    print(f"Ground truth assignment complete: {pos_count} malicious user-day sessions identified out of {len(df):,}.")
    return df
