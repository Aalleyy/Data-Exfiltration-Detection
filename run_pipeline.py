import sys
import importlib

preprocess_mod = importlib.import_module("scripts.01_preprocess")
train_mod = importlib.import_module("scripts.02_train_models")
eval_mod = importlib.import_module("scripts.03_evaluate")
export_mod = importlib.import_module("scripts.04_export_models")

def main():
    print("===================================================================")
    print("   STARTING MASTER MULTI-AGENT INSIDER THREAT PIPELINE EXECUTION   ")
    print("===================================================================\n")
    
    preprocess_mod.run_preprocessing()
    train_mod.train_models()
    eval_mod.evaluate_pipeline()
    export_mod.export_deployment_artifacts()
    
    print("===================================================================")
    print("         PIPELINE EXECUTION FINISHED SUCCESSFULLY ALL STAGES       ")
    print("===================================================================")

if __name__ == "__main__":
    main()
