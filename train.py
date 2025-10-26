import warnings
import os
import pandas as pd
import numpy as np
import json
import time
from multiprocessing import freeze_support
from pymatgen.core.structure import Structure
from pymatgen.analysis.local_env import VoronoiNN
import torch
import torch.nn as nn
from torch.nn import Linear, Dropout
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GraphDataLoader
from torch_geometric.nn import CGConv, global_mean_pool
from torch_geometric.data import Dataset as GeoDataset
from torch.utils.data import SubsetRandomSampler
from tqdm import tqdm

# ======================================================================
# --- 1. CONFIGURATION ---
# ======================================================================

ATOM_INIT_PATH = "data/atom_init.json"
TRAIN_CSV_PATH = "data/id_prop_train.csv"
TRAIN_CIF_DIR = "data/cifs_train"
TRAIN_PROCESSED_DIR = "data/processed_train"

MODEL_SAVE_PATH = "cgcnn_model_tuned_batch.pth"
BATCH_SIZE = 16
LEARNING_RATE = 8e-5
EPOCHS = 800
HIDDEN_SIZE = 64
DROPOUT_PROB = 0.35
WEIGHT_DECAY = 1e-5
EDGE_FEATURE_SIZE = 50

# --- System & Other Config ---
NUM_WORKERS = 0  # 0 is safer for multiprocessing on different systems
PIN_MEMORY = False
SCHEDULER_PATIENCE = 100
EARLY_STOP_PATIENCE = 100
CHECKPOINT_EPOCHS = 10

# ======================================================================
# --- 2. CLASSES (AtomFeaturizer, GaussianDistance, CGCNN, Dataset) ---
# ======================================================================

# --- AtomFeaturizer Class ---
class AtomFeaturizer:
    def __init__(self, atom_init_path=ATOM_INIT_PATH):
        if not os.path.exists(atom_init_path):
            raise FileNotFoundError(
                f"{atom_init_path} not found. Please make sure 'atom_init.json' is in the 'data' folder.")
        with open(atom_init_path) as f:
            self.atom_features_dict = json.load(f)
        self.atom_feature_size = len(self.atom_features_dict['1'])

    def get_atom_features(self, atomic_num):
        str_atomic_num = str(atomic_num)
        if str_atomic_num in self.atom_features_dict:
            return self.atom_features_dict[str_atomic_num]
        else:
            print(f"Warning: Atom {atomic_num} not in {ATOM_INIT_PATH}. Using zeros.")
            return [0.0] * self.atom_feature_size

# --- Gaussian Expansion for Edge Features ---
class GaussianDistance(nn.Module):
    def __init__(self, start=0.0, stop=8.0, num_gaussians=EDGE_FEATURE_SIZE):
        super(GaussianDistance, self).__init__()
        self.num_gaussians = num_gaussians
        centers = torch.linspace(start, stop, num_gaussians)
        self.centers = nn.Parameter(centers, requires_grad=False)
        self.width = (stop - start) / num_gaussians

    def forward(self, distances):
        distances = distances.view(-1, 1)
        diff = distances - self.centers
        exponent = -1 * (diff ** 2) / (self.width ** 2)
        return torch.exp(exponent)


# --- CGCNN Model Class ---
class SimpleCGCNN(nn.Module):
    def __init__(self, atom_feat_size, edge_feat_size, hidden_size=HIDDEN_SIZE, dropout_prob=DROPOUT_PROB):
        super(SimpleCGCNN, self).__init__()
        self.edge_feat_size = edge_feat_size
        self.atom_embedding = Linear(atom_feat_size, hidden_size)
        self.edge_expansion = GaussianDistance(start=0.0, stop=8.0, num_gaussians=self.edge_feat_size)
        self.conv1 = CGConv(hidden_size, self.edge_feat_size)
        self.conv2 = CGConv(hidden_size, self.edge_feat_size)
        self.conv3 = CGConv(hidden_size, self.edge_feat_size)
        self.dropout = Dropout(p=dropout_prob)
        self.fc = Linear(hidden_size, 1)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        edge_attr = self.edge_expansion(edge_attr)
        x = F.relu(self.atom_embedding(x))
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = F.relu(self.conv3(x, edge_index, edge_attr))
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        x = self.fc(x)
        return x

# --- CrystalGraphDataset Class (Pre-processes CIFs to graphs) ---
class CrystalGraphDataset(GeoDataset):
    """Converts CIFs to graphs once and saves them."""

    def __init__(self, root, csv_path, cif_dir, featurizer, radius=8.0, max_neighbors=12, transform=None,
                 pre_transform=None, pre_filter=None):
        self.csv_path = csv_path
        self.cif_dir = cif_dir
        self.featurizer = featurizer
        self.radius = radius
        self.max_neighbors = max_neighbors

        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Error: {self.csv_path} not found. Please run data preparation first.")

        self.df = pd.read_csv(self.csv_path)
        super().__init__(root, transform, pre_transform, pre_filter)

    @property
    def raw_dir(self):
        return os.path.dirname(self.csv_path)

    @property
    def processed_dir(self):
        return self.root

    @property
    def raw_file_names(self):
        return [os.path.basename(self.csv_path)]

    @property
    def processed_file_names(self):
        return [f'data_{i}.pt' for i in range(len(self.df))]

    def len(self):
        return len(self.df)

    def process(self):
        print(f"--- Pre-processing CIFs into graphs... This will only run once. ---")
        print(f"--- Saving processed graphs to {self.processed_dir} ---")

        for idx, row in tqdm(self.df.iterrows(), total=len(self.df), desc=f"Processing CIFs from {self.cif_dir}"):
            material_id = row['id']
            target_property = row['property']
            cif_path = os.path.join(self.cif_dir, f"{material_id}.cif")

            if not os.path.exists(cif_path):
                print(f"Warning: CIF file not found {cif_path} for ID {material_id}. Skipping.")
                torch.save(None, os.path.join(self.processed_dir, f'data_{idx}.pt'))
                continue

            data = None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=UserWarning)
                    structure = Structure.from_file(cif_path)

                atom_features = []
                for atom in structure:
                    if not atom.is_ordered:
                        avg_feat = np.zeros(self.featurizer.atom_feature_size)
                        for el, occupancy in atom.species.items():
                            avg_feat += np.array(self.featurizer.get_atom_features(el.Z)) * occupancy
                        atom_features.append(avg_feat)
                    else:
                        atom_num = atom.specie.Z
                        atom_features.append(self.featurizer.get_atom_features(atom_num))
                x = torch.tensor(np.array(atom_features), dtype=torch.float)

                vnn = VoronoiNN(cutoff=self.radius, allow_pathological=True)
                all_neighbors = vnn.get_all_nn_info(structure)

                edge_indices = []
                edge_attrs = []
                for i, neighbors in enumerate(all_neighbors):
                    neighbors = sorted(neighbors, key=lambda x: x['weight'])[:self.max_neighbors]
                    for neighbor_info in neighbors:
                        j = neighbor_info['site_index']
                        distance = neighbor_info['weight']
                        edge_indices.append([i, j])
                        edge_attrs.append([distance])

                if not edge_indices:
                    edge_index = torch.empty((2, 0), dtype=torch.long)
                    edge_attr = torch.empty((0, 1), dtype=torch.float)
                else:
                    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
                    edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

                y = torch.tensor(target_property, dtype=torch.float)
                data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, material_id=material_id)

            except Exception as e:
                print(f"Error processing {cif_path} (ID: {material_id}): {e}. Skipping.")
                data = None

            torch.save(data, os.path.join(self.processed_dir, f'data_{idx}.pt'))

    def get(self, idx):
        data = torch.load(os.path.join(self.processed_dir, f'data_{idx}.pt'))
        return data

# --- Wrapper Dataset Class ---
class InMemoryDatasetWrapper(GeoDataset):
    def __init__(self, data_list):
        super().__init__()
        self.data_list = data_list

    def len(self):
        return len(self.data_list)

    def get(self, idx):
        return self.data_list[idx]

# ======================================================================
# --- 3. MAIN TRAINING FUNCTION ---
# ======================================================================

def main_training():
    """
    Runs the complete model training step.
    """
    warnings.filterwarnings("ignore", message="Issues encountered while parsing CIF")
    warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- Using device: {device} ---")
    if device.type == 'cpu':
        print("Warning: No GPU found. Training will be slow.")

    featurizer = AtomFeaturizer(atom_init_path=ATOM_INIT_PATH)
    atom_feat_size = featurizer.atom_feature_size
    print(f"Loaded atom features with vector size: {atom_feat_size}")

    # --- Instantiate the Dataset (using TRAINING paths) ---
    print("--- Loading TRAINING dataset... ---")
    try:
        dataset = CrystalGraphDataset(root=TRAIN_PROCESSED_DIR,
                                      csv_path=TRAIN_CSV_PATH,
                                      cif_dir=TRAIN_CIF_DIR,
                                      featurizer=featurizer,
                                      radius=8.0,
                                      max_neighbors=12)
        print("--- Dataset loaded. ---")
    except FileNotFoundError as e:
        print(f"{e}")
        print("Stopping training. Please ensure data preparation ran successfully.")
        return

    # --- Load all graphs into RAM once ---
    print("--- Loading all processed graphs into memory... ---")
    data_list = []
    for i in tqdm(range(len(dataset)), desc="Loading graphs"):
        try:
            data = dataset.get(i)
            if data is not None and data.x is not None and data.edge_index is not None:
                data_list.append(data)
        except Exception as e:
            print(f"Error loading processed file {i}: {e}. Skipping.")

    print("--- All graphs loaded into RAM. ---")

    original_count = len(dataset)
    data_list = [data for data in data_list if data is not None]
    print(f"--- Successfully loaded {len(data_list)} / {original_count} graphs. ---")

    if len(data_list) == 0:
        print("Error: No data was loaded successfully. Aborting training.")
        return

    if len(data_list) < 0.9 * original_count:
        print(
            "Warning: More than 10% of data failed to load. Check your 'data/cifs_train' and 'data/processed_train' folders.")

    # --- Wrap list into a Dataset and Split using Samplers ---
    in_memory_dataset = InMemoryDatasetWrapper(data_list)
    total_samples = len(in_memory_dataset)
    train_size = int(0.8 * total_samples)

    if train_size == 0 or total_samples - train_size == 0:
        print(f"Error: Not enough data ({total_samples} samples) to create train/test split. Aborting.")
        return

    indices = list(range(total_samples))
    np.random.shuffle(indices)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]  # This is a validation set

    train_sampler = SubsetRandomSampler(train_indices)
    test_sampler = SubsetRandomSampler(test_indices)  # Validation sampler

    print(f"--- Splitting data: {len(train_indices)} train, {len(test_indices)} validation ---")
    print(f"--- Using {NUM_WORKERS} workers (all data in RAM) ---")

    train_loader = GraphDataLoader(in_memory_dataset,
                                   batch_size=BATCH_SIZE,
                                   sampler=train_sampler,
                                   shuffle=False,
                                   num_workers=NUM_WORKERS,
                                   pin_memory=PIN_MEMORY)

    test_loader = GraphDataLoader(in_memory_dataset,
                                  batch_size=BATCH_SIZE,
                                  sampler=test_sampler,
                                  shuffle=False,
                                  num_workers=NUM_WORKERS,
                                  pin_memory=PIN_MEMORY)

    model = SimpleCGCNN(atom_feat_size=atom_feat_size,
                        edge_feat_size=EDGE_FEATURE_SIZE,
                        hidden_size=HIDDEN_SIZE,
                        dropout_prob=DROPOUT_PROB).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, 'min',
                                               factor=0.5,
                                               patience=SCHEDULER_PATIENCE,
                                               verbose=True)

    print("--- Starting Training (with real atom features) ---")

    total_start_time = time.time()
    best_test_rmse = float('inf')
    patience_counter = 0

    for epoch in range(EPOCHS):
        epoch_start_time = time.time()

        model.train()
        total_loss = 0
        items_count = 0
        for data in train_loader:
            if data is None: continue
            data = data.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output.squeeze(), data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * data.num_graphs
            items_count += data.num_graphs

        avg_loss = total_loss / items_count if items_count > 0 else 0
        epoch_duration = time.time() - epoch_start_time

        if (epoch + 1) % CHECKPOINT_EPOCHS == 0:
            model.eval()
            test_loss = 0
            test_items_count = 0
            with torch.no_grad():
                for test_data in test_loader:
                    if test_data is None: continue
                    test_data = test_data.to(device)
                    output = model(test_data)
                    test_loss += criterion(output.squeeze(), test_data.y).item() * test_data.num_graphs
                    test_items_count += test_data.num_graphs

            avg_test_loss = test_loss / test_items_count if test_items_count > 0 else 0
            current_test_rmse = np.sqrt(avg_test_loss)

            print(
                f"Epoch {epoch + 1}/{EPOCHS}, Avg Train Loss: {avg_loss:.4f}, Avg VAL RMSE: {current_test_rmse:.4f}, Duration: {epoch_duration:.2f}s")

            scheduler.step(current_test_rmse)

            if current_test_rmse < best_test_rmse:
                best_test_rmse = current_test_rmse
                patience_counter = 0
                try:
                    torch.save(model.state_dict(), MODEL_SAVE_PATH)
                    print(f"--- New best model saved! (RMSE: {best_test_rmse:.4f}) ---")
                except Exception as e:
                    print(f"Error saving model: {e}")
            else:
                patience_counter += CHECKPOINT_EPOCHS
                print(f"--- No improvement. Patience: {patience_counter}/{EARLY_STOP_PATIENCE} ---")

            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"*** EARLY STOPPING TRIGGERED after {epoch + 1} epochs. Best RMSE: {best_test_rmse:.4f} ***")
                break

    total_end_time = time.time()
    print("--- Training Finished ---")
    print(f"Total Training Time: {(total_end_time - total_start_time):.2f}s")
    print(f"--- Best model was saved to {MODEL_SAVE_PATH} ---")

# ======================================================================
# --- 4. SCRIPT EXECUTION ---
# ======================================================================

if __name__ == "__main__":
    freeze_support()  # Recommended for multiprocessing/Windows

    print("===== STARTING MODEL TRAINING =====")

    main_training()

    print("\n===== TRAINING COMPLETE =====")
    print(f"Your trained model is saved as: {MODEL_SAVE_PATH}")
    print(f"You can now run a prediction script to evaluate it.")