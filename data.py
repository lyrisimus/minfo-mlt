import pandas as pd
import os
from pymatgen.ext.matproj import MPRester
from tqdm import tqdm
import warnings
import time
import re

# --- CONFIG ---
SOURCE_TRAIN_CSV = "data/melting_temperature_and_features_training_set.csv"
SOURCE_TEST_CSV = "data/melting_temperature_and_features_test_set.csv"

OUTPUT_TRAIN_ID_PROP_CSV = "data/id_prop_train.csv"
OUTPUT_TEST_ID_PROP_CSV = "data/id_prop_test.csv"

OUTPUT_TRAIN_CIF_DIR = "data/cifs_train"
OUTPUT_TEST_CIF_DIR = "data/cifs_test"

ATOM_INIT_PATH = "data/atom_init.json"
YOUR_MP_API_KEY = "2yB46Ssifh2h0nwIBpeDg4yM112iLuiq"  # Please keep your API key private


def get_formula_and_id(mpr, mp_id):
    """Fetches the pretty formula for a given Materials Project ID."""
    try:
        summary = mpr.summary.search(material_ids=[mp_id])
        if not summary:
            print(f"Warning: No summary found for {mp_id}")
            return None, None

        # --- FIX ---
        # New API versions return a dict, not an object.
        # Changed .formula_pretty to ['formula_pretty']
        formula_pretty = summary[0]['formula_pretty']
        # --- END FIX ---

        # Create a safe filename from the formula
        safe_id = re.sub(r'[()\[\]\s,]', '', formula_pretty)
        return safe_id, mp_id
    except Exception as e:
        print(f"Error fetching formula for {mp_id}: {e}")
        return None, None


def generate_id_prop_csv(source_csv, output_csv):
    """
    Reads the source CSV, extracts mp-id and melt_temp_K,
    and saves them to a new 'id_prop.csv' file.
    """
    if not os.path.exists(source_csv):
        print(f"Error: Source file not found at {source_csv}")
        return None

    print(f"Generating {output_csv} from {source_csv}...")
    df = pd.read_csv(source_csv)

    # Rename columns to match CGCNN format (id, property)
    df_id_prop = df[['mp-id', 'melt_temp_K']].rename(
        columns={'mp-id': 'id', 'melt_temp_K': 'property'}
    )

    # Clean data: drop rows with missing values and duplicates
    df_id_prop = df_id_prop.dropna(subset=['id', 'property'])
    df_id_prop = df_id_prop.drop_duplicates(subset=['id'], keep='first')

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # Save to a temporary file first, will be overwritten by final list
    df_id_prop.to_csv(output_csv + ".temp", index=False)
    print(f"Temporary id_prop file generated with {len(df_id_prop)} entries.")
    return df_id_prop


def download_cif_files(df_id_prop, output_cif_dir):
    """
    Downloads CIF files from the Materials Project for each ID in the dataframe.
    Renames CIF files to their chemical formula.
    """
    os.makedirs(output_cif_dir, exist_ok=True)

    try:
        mpr = MPRester(YOUR_MP_API_KEY)
        print("Successfully connected to Materials Project API.")
    except Exception as e:
        print(f"Error connecting to Materials Project API: {e}. Cannot download CIFs.")
        return []

    print(f"Starting CIF download to {output_cif_dir}...")

    final_id_prop_list = []  # To store entries that were successfully downloaded

    for index, row in tqdm(df_id_prop.iterrows(), total=len(df_id_prop), desc=f"Downloading CIFs to {output_cif_dir}"):
        mp_id = row['id']
        melt_temp = row['property']

        # Get formula to use as the new ID/filename
        formula_id, found_mp_id = get_formula_and_id(mpr, mp_id)

        if not formula_id:
            print(f"Skipping {mp_id}: Could not get formula.")
            continue

        cif_filepath = os.path.join(output_cif_dir, f"{formula_id}.cif")

        # Check if file already exists
        if os.path.exists(cif_filepath):
            final_id_prop_list.append({'id': formula_id, 'property': melt_temp})
            continue  # Skip download if file is already there

        # Download the structure
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # Suppress pymatgen warnings
                structure = mpr.get_structure_by_material_id(mp_id)

            if structure:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    structure.to(filename=cif_filepath)  # Save CIF file

                # Add to our final list only if download was successful
                final_id_prop_list.append({'id': formula_id, 'property': melt_temp})
            else:
                print(f"Warning: Structure not found for {mp_id}. Skipping.")

        except Exception as e:
            print(f"Error downloading {mp_id}: {e}. Skipping.")

        time.sleep(0.1)  # Be polite to the MP API

    return final_id_prop_list


def process_dataset(source_csv_path, output_id_prop_path, output_cif_dir_path, dataset_name):
    """
    Runs the full data preparation pipeline for a given dataset.
    """
    print(f"\n--- Processing {dataset_name.upper()} DATASET ---")

    # 1. Generate the initial id_prop.csv from the source file
    df_id_prop_temp = generate_id_prop_csv(source_csv_path, output_id_prop_path)

    if df_id_prop_temp is None:
        print(f"Stopping {dataset_name} processing: Source file was not found or was empty.")
        return

    # 2. Download CIF files based on the generated list
    final_data_list = download_cif_files(df_id_prop_temp, output_cif_dir_path)

    # 3. Create the final id_prop.csv using the new formula-based IDs
    if final_data_list:
        df_final_id_prop = pd.DataFrame(final_data_list)
        df_final_id_prop.to_csv(output_id_prop_path, index=False)
        print(
            f"\n--- Final {output_id_prop_path} generated with {len(df_final_id_prop)} entries using FORMULA IDs. ---")
        # Clean up temporary file
        if os.path.exists(output_id_prop_path + ".temp"):
            os.remove(output_id_prop_path + ".temp")
    else:
        print(f"\n--- {dataset_name.upper()} Setup Failed ---")
        print(f"Could not generate final {output_id_prop_path}.")


if __name__ == "__main__":
    print("--- CGCNN Data Setup Workflow ---")

    # Create the main 'data' directory if it doesn't exist
    os.makedirs('data', exist_ok=True)

    # Check for atom_init.json file once
    if not os.path.exists(ATOM_INIT_PATH):
        print(f"Warning: {ATOM_INIT_PATH} not found. CGCNN training will fail.")
    else:
        print(f"Atom features file confirmed to exist at {ATOM_INIT_PATH}.")

    # --- Process TRAINING Data ---
    process_dataset(
        source_csv_path=SOURCE_TRAIN_CSV,
        output_id_prop_path=OUTPUT_TRAIN_ID_PROP_CSV,
        output_cif_dir_path=OUTPUT_TRAIN_CIF_DIR,
        dataset_name="train"
    )

    # --- Process TESTING Data ---
    process_dataset(
        source_csv_path=SOURCE_TEST_CSV,
        output_id_prop_path=OUTPUT_TEST_ID_PROP_CSV,
        output_cif_dir_path=OUTPUT_TEST_CIF_DIR,
        dataset_name="test"
    )

    print("\n--- Full Data Setup Workflow Complete ---")