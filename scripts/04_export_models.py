import os
import shutil
from src.utils.helpers import load_config

def export_deployment_artifacts():
    print("=== Step 4: Exporting Models & Runtime Artifacts for Deployment ===")
    config = load_config()
    export_dir = config.get("data", {}).get("export_dir", "deployment")
    os.makedirs(export_dir, exist_ok=True)
    
    # Files to copy
    artifacts = [
        config.get("data", {}).get("agent1_path", "models/agent1_cae_v10ds.pth"),
        config.get("data", {}).get("agent3_path", "models/agent3_baselines_v10ds.pkl"),
        config.get("data", {}).get("agent4_path", "models/agent4_orchestrator_v10ds.pkl"),
        config.get("data", {}).get("scaler_path", "models/scaler.pkl"),
        config.get("data", {}).get("user_mapping_pkl", "data/processed/user_mapping.pkl")
    ]
    
    for art in artifacts:
        if os.path.exists(art):
            dest = os.path.join(export_dir, os.path.basename(art))
            shutil.copy2(art, dest)
            print(f"  Copied {art} -> {dest}")
        else:
            print(f"  Warning: Artifact not found: {art}")
            
    # Copy config
    shutil.copy2("config/config.yaml", os.path.join(export_dir, "config.yaml"))
    print(f"  Copied config.yaml -> {export_dir}/config.yaml")
    print("=== Step 4 Completed Successfully ===\n")

if __name__ == "__main__":
    export_deployment_artifacts()
