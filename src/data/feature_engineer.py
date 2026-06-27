import os
import re
import numpy as np
import pandas as pd

def _extract_date_hour(df, date_col='date'):
    dt = pd.to_datetime(df[date_col])
    df['cal_date'] = dt.dt.strftime('%Y-%m-%d')
    df['hour'] = dt.dt.hour + dt.dt.minute / 60.0
    df['is_after_hours'] = ((df['hour'] < 7.0) | (df['hour'] >= 19.0)).astype(int)
    df['is_weekend'] = dt.dt.dayofweek.isin([5, 6]).astype(int)
    return df

def process_logon(raw_dir):
    print("  Processing logon.csv...")
    logon = pd.read_csv(os.path.join(raw_dir, "logon.csv"))
    logon = _extract_date_hour(logon)
    
    # Baseline PC per user
    user_pc = logon.groupby('user')['pc'].agg(lambda x: x.mode()[0] if not x.empty else '').to_dict()
    logon['non_assigned_pc'] = [1 if pc != user_pc.get(u, pc) else 0 for u, pc in zip(logon['user'], logon['pc'])]
    
    logons_only = logon[logon['activity'].str.lower() == 'logon']
    logoffs_only = logon[logon['activity'].str.lower() == 'logoff']
    
    g_logon = logons_only.groupby(['user', 'cal_date']).agg(
        logon_after_hours=('is_after_hours', 'sum'),
        logon_weekend=('is_weekend', 'sum'),
        unique_pcs_logon=('pc', 'nunique'),
        logon_non_assigned_pc=('non_assigned_pc', 'max'),
        first_logon_hour=('hour', 'min')
    ).reset_index()
    
    g_logoff = logoffs_only.groupby(['user', 'cal_date']).agg(
        last_logoff_hour=('hour', 'max')
    ).reset_index()
    
    merged = pd.merge(g_logon, g_logoff, on=['user', 'cal_date'], how='outer').fillna(0)
    merged['session_duration_hours'] = np.maximum(0, merged['last_logoff_hour'] - merged['first_logon_hour'])
    return merged

def process_device(raw_dir):
    print("  Processing device.csv...")
    device = pd.read_csv(os.path.join(raw_dir, "device.csv"))
    device = _extract_date_hour(device)
    connects = device[device['activity'].str.lower() == 'connect']
    
    g_dev = connects.groupby(['user', 'cal_date']).agg(
        usb_connects=('activity', 'count'),
        usb_after_hours=('is_after_hours', 'sum')
    ).reset_index()
    return g_dev

def process_file(raw_dir):
    print("  Processing file.csv...")
    file_df = pd.read_csv(os.path.join(raw_dir, "file.csv"))
    file_df = _extract_date_hour(file_df)
    
    file_df['is_open'] = (file_df['activity'].astype(str).str.lower() == 'file open').astype(int)
    file_df['is_copy'] = (file_df['activity'].astype(str).str.lower() == 'file copy').astype(int)
    
    if 'to_removable_media' in file_df.columns:
        file_df['is_removable'] = file_df['to_removable_media'].fillna(False).astype(bool).astype(int)
    else:
        removable_regex = re.compile(r'^[D-Z]:\\', re.IGNORECASE)
        file_df['is_removable'] = file_df['filename'].astype(str).apply(lambda x: 1 if removable_regex.match(x) else 0)
    
    g_file = file_df.groupby(['user', 'cal_date']).agg(
        file_open=('is_open', 'sum'),
        file_copy=('is_copy', 'sum'),
        file_to_removable=('is_removable', 'sum'),
        file_after_hours=('is_after_hours', 'sum')
    ).reset_index()
    return g_file

def process_email_stream(raw_dir):
    print("  Streaming email.csv in chunks (500k rows)...")
    chunks = []
    for chunk in pd.read_csv(os.path.join(raw_dir, "email.csv"), chunksize=500000):
        chunk = _extract_date_hour(chunk)
        chunk['is_external'] = ~chunk['to'].astype(str).str.contains('@dtaa.com', case=False, na=False)
        att_str = chunk['attachments'].astype(str).str.strip()
        chunk['has_att'] = ((chunk['size'] > 0) & (att_str != '') & (att_str.str.lower() != 'nan')).astype(int)
        chunk['is_large'] = (chunk['size'] > 100000).astype(int)
        
        # Check if sending to self/personal external email
        chunk['to_self_ext'] = [1 if (ext and str(u).lower()[:3] in str(to).lower()) else 0 
                                for u, ext, to in zip(chunk['user'], chunk['is_external'], chunk['to'])]
        
        g = chunk.groupby(['user', 'cal_date']).agg(
            email_sent=('activity', 'count'),
            email_sent_external=('is_external', 'sum'),
            email_with_attachments=('has_att', 'sum'),
            email_large_size=('is_large', 'sum'),
            email_to_self_external=('to_self_ext', 'sum'),
            email_after_hours=('is_after_hours', 'sum')
        ).reset_index()
        chunks.append(g)
    merged = pd.concat(chunks).groupby(['user', 'cal_date']).sum().reset_index()
    return merged

def process_http_stream(raw_dir):
    print("  Streaming http.csv in chunks (500k rows)...")
    job_regex = re.compile(r'monster|careerbuilder|indeed|glassdoor|linkedin/jobs', re.IGNORECASE)
    leak_regex = re.compile(r'wikileaks|dropbox|mega\.nz|pastebin|mediafire', re.IGNORECASE)
    
    chunks = []
    for chunk in pd.read_csv(os.path.join(raw_dir, "http.csv"), chunksize=500000):
        chunk = _extract_date_hour(chunk)
        url_str = chunk['url'].astype(str)
        content_str = chunk['content'].astype(str)
        
        chunk['is_upload'] = ((content_str.str.contains('upload|post', case=False, na=False)) | (url_str.str.contains('upload', case=False, na=False))).astype(int)
        chunk['is_job'] = url_str.apply(lambda x: 1 if job_regex.search(x) else 0)
        chunk['is_leak'] = url_str.apply(lambda x: 1 if leak_regex.search(x) else 0)
        
        g = chunk.groupby(['user', 'cal_date']).agg(
            http_count=('url', 'count'),
            http_uploads=('is_upload', 'sum'),
            http_job_sites=('is_job', 'sum'),
            http_cloud_and_leak_sites=('is_leak', 'sum'),
            http_after_hours=('is_after_hours', 'sum')
        ).reset_index()
        chunks.append(g)
    merged = pd.concat(chunks).groupby(['user', 'cal_date']).sum().reset_index()
    return merged

def compute_rolling_zscores(df):
    print("  Computing 30-day rolling Z-score deviations per user...")
    metrics = [
        'logon_after_hours', 'http_cloud_and_leak_sites', 'email_sent_external',
        'usb_connects', 'file_to_removable', 'file_copy', 'after_hours_ratio', 'total_events'
    ]
    df['cal_date_dt'] = pd.to_datetime(df['cal_date'])
    df.sort_values(['user', 'cal_date_dt'], inplace=True)
    
    for m in metrics:
        z_col = f"z_{m}"
        # Rolling 30 window per user
        roll_mean = df.groupby('user')[m].transform(lambda x: x.rolling(30, min_periods=1).mean())
        roll_std = df.groupby('user')[m].transform(lambda x: x.rolling(30, min_periods=1).std()).fillna(0)
        df[z_col] = (df[m] - roll_mean) / (roll_std + 1e-5)
        
    df.drop(columns=['cal_date_dt'], inplace=True, errors='ignore')
    return df

def build_data_exfiltration_features(raw_dir: str):
    logon = process_logon(raw_dir)
    device = process_device(raw_dir)
    file_df = process_file(raw_dir)
    email = process_email_stream(raw_dir)
    http = process_http_stream(raw_dir)
    
    print("  Merging all feature categories by user and cal_date...")
    df = pd.merge(logon, device, on=['user', 'cal_date'], how='outer')
    df = pd.merge(df, file_df, on=['user', 'cal_date'], how='outer')
    df = pd.merge(df, email, on=['user', 'cal_date'], how='outer')
    df = pd.merge(df, http, on=['user', 'cal_date'], how='outer').fillna(0)
    
    df['total_events'] = df['logon_after_hours'] + df['usb_connects'] + df['file_open'] + df['email_sent'] + df['http_count']
    all_after = df['logon_after_hours'] + df['usb_after_hours'] + df['file_after_hours'] + df['email_after_hours'] + df['http_after_hours']
    df['after_hours_ratio'] = all_after / np.maximum(1, df['total_events'])
    
    df = compute_rolling_zscores(df)
    return df

def build_orchestrator_features_with_blackboard(blackboard):
    scores_cae = blackboard.read('agent1', 'scores')
    scores_nlp = blackboard.read('agent2', 'scores')
    scores_temp = blackboard.read('agent3', 'scores')
    
    flag_cae = blackboard.get_flag('agent1', 'high_flag')
    flag_nlp = blackboard.get_flag('agent2', 'high_flag')
    
    if scores_cae is None:
        raise ValueError("Agent 1 scores missing from blackboard!")
    if scores_nlp is None:
        scores_nlp = np.zeros_like(scores_cae)
    if scores_temp is None:
        scores_temp = np.zeros_like(scores_cae)
    if len(flag_cae) == 0:
        flag_cae = np.zeros(len(scores_cae), dtype=bool)
    if len(flag_nlp) == 0:
        flag_nlp = np.zeros(len(scores_cae), dtype=bool)
        
    inter_cae_nlp = scores_cae * scores_nlp
    inter_cae_temp = scores_cae * scores_temp
    inter_nlp_temp = scores_nlp * scores_temp
    inter_all = scores_cae * scores_nlp * scores_temp
    agreement_count = flag_cae.astype(float) + flag_nlp.astype(float)
    
    X_orch = np.column_stack([
        scores_cae, scores_nlp, scores_temp,
        inter_cae_nlp, inter_cae_temp, inter_nlp_temp, inter_all,
        flag_cae.astype(float), flag_nlp.astype(float), agreement_count
    ])
    return X_orch
