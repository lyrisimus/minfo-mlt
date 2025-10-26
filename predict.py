import warnings
import os
import numpy as np
import json
import torch
import torch.nn as nn
from torch.nn import Linear, Dropout
from torch_geometric.data import Data
from torch_geometric.nn import CGConv, global_mean_pool
import torch.nn.functional as F
from pymatgen.core.structure import Structure
from pymatgen.analysis.local_env import VoronoiNN
import pandas as pd
from tqdm import tqdm

# ======================================================================
# --- 1. CONFIGURATION ---
# ======================================================================

# --- Model Path ---
MODEL_PATH = "cgcnn_model_tuned_batch.pth"

# --- Paths to TEST data ---
ATOM_INIT_PATH = "data/atom_init.json"
ID_PROP_CSV = "data/id_prop_test.csv"
CIF_DIR = "data/cifs_test"

# --- Report Path ---
REPORT_DIR = "report"
REPORT_PATH = os.path.join(REPORT_DIR, "test_predictions.csv")

# --- Model Hyperparameters (MUST MATCH TRAINING) ---
HIDDEN_SIZE = 64
DROPOUT_PROB = 0.35
EDGE_FEATURE_SIZE = 50
MAX_NEIGHBORS = 12
RADIUS = 8.0

warnings.filterwarnings("ignore")


# ======================================================================
# --- 2. CLASSES (Copied from training script) ---
# ======================================================================

# --- AtomFeaturizer ---
class AtomFeaturizer:
    def __init__(self, atom_init_path=ATOM_INIT_PATH):
        if not os.path.exists(atom_init_path):
            raise FileNotFoundError(f"Error: {atom_init_path} not found.")
        with open(atom_init_path) as f:
            self.atom_features_dict = json.load(f)
        self.atom_feature_size = len(self.atom_features_dict['1'])

    def get_atom_features(self, atomic_num):
        str_atomic_num = str(atomic_num)
        return [float(x) for x in self.atom_features_dict.get(str_atomic_num, [0.0] * self.atom_feature_size)]


# --- GaussianDistance ---
class GaussianDistance(nn.Module):
    def __init__(self, start=0.0, stop=RADIUS, num_gaussians=EDGE_FEATURE_SIZE):
        super(GaussianDistance, self).__init__()
        centers = torch.linspace(start, stop, num_gaussians)
        self.centers = nn.Parameter(centers, requires_grad=False)
        self.width = (stop - start) / num_gaussians

    def forward(self, distances):
        distances = distances.view(-1, 1)
        exponent = -1 * ((distances - self.centers) ** 2) / (self.width ** 2)
        return torch.exp(exponent)


# --- CGCNN MODEL ---
class SimpleCGCNN(nn.Module):
    def __init__(self, atom_feat_size, edge_feat_size, hidden_size, dropout_prob):
        super(SimpleCGCNN, self).__init__()
        self.edge_expansion = GaussianDistance(num_gaussians=edge_feat_size)
        self.atom_embedding = Linear(atom_feat_size, hidden_size)
        self.conv1 = CGConv(hidden_size, edge_feat_size)
        self.conv2 = CGConv(hidden_size, edge_feat_size)
        self.conv3 = CGConv(hidden_size, edge_feat_size)
        self.dropout = Dropout(p=dropout_prob)
        self.fc = Linear(hidden_size, 1)

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # FIX: Handle single prediction (no batch attribute)
        if hasattr(data, 'batch'):
            batch = data.batch
        else:
            # Создаем "batch" тензор для одного графа
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

        edge_attr = self.edge_expansion(edge_attr)
        x = F.relu(self.atom_embedding(x))
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = F.relu(self.conv3(x, edge_index, edge_attr))
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ======================================================================
# --- 3. HELPER FUNCTIONS (Prediction) ---
# ======================================================================

def create_graph_from_cif(cif_path, featurizer, radius=RADIUS, max_neighbors=MAX_NEIGHBORS):
    """
    Создает один граф PyG из CIF-файла.
    Логика скопирована из CrystalGraphDataset.process()
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            structure = Structure.from_file(cif_path)

        atom_features = []
        for atom in structure:
            if not atom.is_ordered:
                avg_feat = np.zeros(featurizer.atom_feature_size)
                for el, occupancy in atom.species.items():
                    avg_feat += np.array(featurizer.get_atom_features(el.Z)) * occupancy
                atom_features.append(avg_feat)
            else:
                atom_num = atom.specie.Z
                atom_features.append(featurizer.get_atom_features(atom_num))
        x = torch.tensor(np.array(atom_features), dtype=torch.float)

        vnn = VoronoiNN(cutoff=radius, allow_pathological=True)
        all_neighbors = vnn.get_all_nn_info(structure)

        edge_indices = []
        edge_attrs = []
        for i, neighbors in enumerate(all_neighbors):
            neighbors = sorted(neighbors, key=lambda x: x['weight'])[:max_neighbors]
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

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    except Exception as e:
        print(f"Error processing CIF {cif_path}: {e}")
        return None


def compute_metrics(y_true, y_pred):
    """Рассчитывает RMSE и MAE."""
    errors = y_pred - y_true
    rmse = np.sqrt(np.mean(errors ** 2))
    mae = np.mean(np.abs(errors))
    return rmse, mae


# ======================================================================
# --- 4. MAIN PREDICTION FUNCTION ---
# ======================================================================

def run_prediction():
    print(f"--- Loading TEST dataset from {ID_PROP_CSV} ---")
    try:
        df_props = pd.read_csv(ID_PROP_CSV)
        # Создаем словарь {formula_id: actual_temp} для быстрой проверки
        tm_lookup = df_props.set_index('id')['property'].to_dict()

        cif_files = [f for f in os.listdir(CIF_DIR) if f.endswith('.cif')]
        if not cif_files:
            print(f"Error: No .cif files found in {CIF_DIR}")
            return None

    except FileNotFoundError as e:
        print(f"Error: Input files not found. {e}")
        print("Please ensure 'id_prop_test.csv' and 'cifs_test/' exist.")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    featurizer = AtomFeaturizer()
    atom_feat_size = featurizer.atom_feature_size

    print(f"--- Loading model from {MODEL_PATH} ---")
    model = SimpleCGCNN(atom_feat_size, EDGE_FEATURE_SIZE, HIDDEN_SIZE, DROPOUT_PROB).to(device)

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found: {MODEL_PATH}")
        print("Did you run the training script successfully?")
        return None

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()  # Переводим модель в режим оценки (отключает dropout)

    results = []  # Cписок для хранения {formula, actual, predicted}

    print(f"--- Running predictions on {len(cif_files)} test CIFs ---")
    for filename in tqdm(cif_files, desc="Predicting"):
        formula_id = os.path.splitext(filename)[0]
        cif_path = os.path.join(CIF_DIR, filename)

        # Находим реальное значение температуры
        actual_temp = tm_lookup.get(formula_id)
        if actual_temp is None:
            print(f"Warning: Formula {formula_id} found in CIFs but not in {ID_PROP_CSV}. Skipping.")
            continue

        # Создаем граф
        graph_data = create_graph_from_cif(cif_path, featurizer)
        if graph_data is None:
            continue

        # Запускаем предсказание
        with torch.no_grad():  # Отключаем расчет градиентов
            graph_data = graph_data.to(device)
            predicted_value = model(graph_data)

            results.append({
                "formula_id": formula_id,
                "actual_temp_K": actual_temp,
                "predicted_temp_K": predicted_value.item()
            })

    if not results:
        print("Error: No samples were processed successfully.")
        return None

    return pd.DataFrame(results)


# ======================================================================
# --- 5. SCRIPT EXECUTION ---
# ======================================================================

if __name__ == "__main__":
    os.makedirs(REPORT_DIR, exist_ok=True)

    df_results = run_prediction()

    if df_results is not None:
        # Рассчитываем итоговые метрики
        rmse, mae = compute_metrics(df_results['actual_temp_K'], df_results['predicted_temp_K'])

        print("\n--- TEST SET EVALUATION COMPLETE ---")
        print(f"Root Mean Squared Error (RMSE): {rmse:.2f} K")
        print(f"Mean Absolute Error (MAE):  {mae:.2f} K")

        # Сохраняем таблицу с предсказаниями
        df_results.to_csv(REPORT_PATH, index=False)
        print(f"\nPredictions saved to: {REPORT_PATH}")
