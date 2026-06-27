import os
import sys
import pandas as pd
from src.utils.helpers import load_config, set_seed
from src.data.feature_engineer import build_data_exfiltration_features
from src.data.labeler import assign_ground_truth_labels
from src.data.dataset import prepare_and_package_datasets

def run_preprocessing():
    print("=== Step 1: Data Ingestion & Preprocessing (Data Exfiltration Scope) ===")
    config = load_config()
    set_seed(config.get("hardware", {}).get("seed", 42))
    
    raw_dir = config.get("data", {}).get("raw_dir", "DatasetsRaw/r6.2")
    insiders_path = config.get("data", {}).get("insiders_path", "DatasetsRaw/r6.2/answers/insiders.csv")
    num_cols = config.get("features", {}).get("num_cols", [])
    
    print("Extracting canonical feature vectors across all categories...")
    df = build_data_exfiltration_features(raw_dir)
    
    print("Assigning CERT r6.2 ground truth threat labels...")
    df = assign_ground_truth_labels(df, insiders_path=insiders_path)
    
    # Save processed interim CSV
    processed_csv = config.get("data", {}).get("processed_file", "data/processed/data_exfiltration_content_dataset_updated.csv")
    os.makedirs(os.path.dirname(processed_csv), exist_ok=True)
    df.to_csv(processed_csv, index=False)
    print(f"Saved interim processed dataframe to {processed_csv}")
    
    print("Splitting strictly chronologically and packaging datasets...")
    prepare_and_package_datasets(df, num_cols, config)
    print("=== Step 1 Completed Successfully ===\n")

if __name__ == "__main__":
    run_preprocessing()
