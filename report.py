import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ======================================================================
# --- 1. CONFIGURATION ---
# ======================================================================

# --- Input Files ---
# 1. The "ground truth" test file with the actual temperatures
ACTUAL_DATA_CSV = "data/id_prop_test.csv"

# 2. The CSV file with predictions from YOUR model
#    (This file should be created by your 'predict_model.py' script)
OUR_PREDICTIONS_CSV = "report/test_predictions.csv"

# 3. The CSV file with predictions from the OTHER model
OTHER_MODEL_CSV = "data/output.csv"

# --- Output Files ---
REPORT_DIR = "report"
COMPARISON_PLOT_PATH = os.path.join(REPORT_DIR, "model_comparison_report.png")


# ======================================================================
# --- 2. HELPER FUNCTIONS ---
# ======================================================================

def compute_metrics(y_true, y_pred):
    """Calculates RMSE, MAE, and R2."""
    errors = y_pred - y_true
    rmse = np.sqrt(np.mean(errors ** 2))
    mae = np.mean(np.abs(errors))

    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_res = np.sum(errors ** 2)
    r2 = 1 - (ss_res / ss_total) if ss_total > 0 else 0

    return rmse, mae, r2


def load_dataframe(path, name):
    """Utility function to load a CSV file with error handling."""
    if not os.path.exists(path):
        print(f"Error: {name} file not found at: {path}")
        print("Please make sure the file exists before running this report.")
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"Error loading {name} file: {e}")
        return None


# ======================================================================
# --- 3. MAIN REPORTING FUNCTION ---
# ======================================================================

def generate_comparison_report():
    print("--- Starting Model Comparison Report ---")
    os.makedirs(REPORT_DIR, exist_ok=True)

    # --- 1. Load all data sources ---
    df_actual = load_dataframe(ACTUAL_DATA_CSV, "Actual test data")
    if df_actual is None: return
    # Rename columns for clarity before merging
    df_actual = df_actual.rename(columns={'id': 'formula_id', 'property': 'actual_temp_K'})

    df_ours = load_dataframe(OUR_PREDICTIONS_CSV, "Our model's predictions")
    if df_ours is None: return
    # Ensure 'predicted_temp_K' exists, if not, try to find it
    if 'predicted_temp_K' not in df_ours.columns:
        print(f"Warning: 'predicted_temp_K' column not in {OUR_PREDICTIONS_CSV}.")
        # Try to guess based on 'predict_model.py' output
        if 'predicted_temp_K' in df_ours.columns:
            df_ours = df_ours.rename(columns={'predicted_temp_K': 'predicted_temp_ours'})
        else:
            print("Error: Could not find prediction column in our model's CSV. Exiting.")
            return
    else:
        df_ours = df_ours.rename(columns={'predicted_temp_K': 'predicted_temp_ours'})

    df_other = load_dataframe(OTHER_MODEL_CSV, "Other model's predictions")
    if df_other is None: return

    # --- CHANGED THIS SECTION to match your screenshot ---
    # Rename columns based on the image you provided
    try:
        df_other = df_other.rename(columns={
            "chemical_formula": "formula_id",
            "melting_temperature_in_kelvin": "predicted_temp_other"
        })
        # Check if the required columns exist after renaming
        if 'formula_id' not in df_other.columns or 'predicted_temp_other' not in df_other.columns:
            raise ValueError("Columns 'chemical_formula' or 'melting_temperature_in_kelvin' not found.")

    except Exception as e:
        print(f"Warning: Could not rename columns in other model's CSV: {e}")
        print("Make sure the file has 'chemical_formula' and 'melting_temperature_in_kelvin' columns.")
        return
    # --- End of change ---

    # --- 2. Merge dataframes ---
    # We need a common set of formula_ids to compare fairly.

    # Merge actual values with our predictions
    merged_df = pd.merge(df_actual, df_ours[['formula_id', 'predicted_temp_ours']], on='formula_id', how='inner')

    # Merge the result with the other model's predictions
    merged_df = pd.merge(merged_df, df_other[['formula_id', 'predicted_temp_other']], on='formula_id', how='inner')

    if merged_df.empty:
        print("Error: No common 'formula_id' found between all three files.")
        print("Cannot generate comparison.")
        return

    n_common = len(merged_df)
    print(f"Found {n_common} common materials for comparison.")

    # --- 3. Calculate metrics on the common set ---
    y_true = merged_df['actual_temp_K']

    rmse_ours, mae_ours, r2_ours = compute_metrics(y_true, merged_df['predicted_temp_ours'])
    rmse_other, mae_other, r2_other = compute_metrics(y_true, merged_df['predicted_temp_other'])

    print("\n--- Metrics on Common Test Set ---")
    print(f"Our CGCNN Model (n={n_common}):")
    print(f"  RMSE: {rmse_ours:.2f} K")
    print(f"  MAE:  {mae_ours:.2f} K")
    print(f"  R2:   {r2_ours:.3f}")

    print(f"\nOther GNN Model (n={n_common}):")
    print(f"  RMSE: {rmse_other:.2f} K")
    print(f"  MAE:  {mae_other:.2f} K")
    print(f"  R2:   {r2_other:.3f}")

    # --- 4. Plotting ---
    plt.figure(figsize=(10, 8))

    # Plot Our CGCNN model
    plt.scatter(y_true, merged_df['predicted_temp_ours'], alpha=0.7, s=40, edgecolors='k', linewidth=0.5,
                label='Our CGCNN', color='#1f77b4')

    # Plot Other GNN model
    plt.scatter(y_true, merged_df['predicted_temp_other'], alpha=0.7, s=40, marker='^', edgecolors='k',
                linewidth=0.5,
                label='Other GNN', color='#ff7f0e')

    # Ideal line
    min_val = min(y_true.min(), merged_df['predicted_temp_ours'].min(), merged_df['predicted_temp_other'].min())
    max_val = max(y_true.max(), merged_df['predicted_temp_ours'].max(), merged_df['predicted_temp_other'].max())
    padding = (max_val - min_val) * 0.05
    plt.plot([min_val - padding, max_val + padding], [min_val - padding, max_val + padding], 'r--',
             label='Ideal ($y=x$)', alpha=0.6)

    # Add text box with metrics
    text = (f"Comparison on Test Set (n={n_common})\n\n"
            f"Our CGCNN Model:\n"
            f"RMSE: {rmse_ours:.0f} K\n"
            f"MAE:  {mae_ours:.0f} K\n"
            f"R2:   {r2_ours:.3f}\n\n"
            f"Other GNN Model:\n"
            f"RMSE: {rmse_other:.0f} K\n"
            f"MAE:  {mae_other:.0f} K\n"
            f"R2:   {r2_other:.3f}")

    plt.text(min_val + padding, max_val - padding, text,
             fontsize=10,
             bbox=dict(facecolor='white', alpha=0.9, boxstyle='round,pad=0.8'),
             verticalalignment='top',
             horizontalalignment='left')

    plt.xlabel("Actual Melting Temperature (K)", fontsize=12)
    plt.ylabel("Predicted Melting Temperature (K)", fontsize=12)
    plt.title("Parity Plot: Model Comparison", fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axis('equal')
    plt.xlim(min_val - padding, max_val + padding)
    plt.ylim(min_val - padding, max_val + padding)
    plt.tight_layout()

    plt.savefig(COMPARISON_PLOT_PATH, dpi=300)
    print(f"\n--- Comparison plot saved to: {COMPARISON_PLOT_PATH} ---")
    print("Report complete.")


# ======================================================================
# --- 4. SCRIPT EXECUTION ---
# ======================================================================

if __name__ == "__main__":
    generate_comparison_report()

