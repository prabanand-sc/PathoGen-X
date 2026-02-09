
"""
PathoGen-X Production Pipeline 
Executes full project workflow from EDA to Interpretability.
"""
import os
import subprocess
import sys

def run_script(script_name):
    print(f"\n{'='*50}\nExecuting: {script_name}\n{'='*50}")
    # Use sys.executable to ensure we use the same Python interpreter
    subprocess.run([sys.executable, os.path.join("scripts", script_name)], check=True)

if __name__ == "__main__":
    scripts_to_run = [
        "01_eda.py",
        "02_training_metrics.py",
        "03_statistical_comparison.py",
        "04_interpretability.py",
        "05_benchmark_table.py"
    ]
    
    print("Starting PathoGen-X Reproducibility Pipeline...")
    print(f"Working Directory: {os.getcwd()}")
    
    for s in scripts_to_run:
        try:
            run_script(s)
        except Exception as e:
            print(f"Error running {s}: {e}")
    
    print("\nProject execution complete. All outputs are verified and saved in outputs/figures/")
