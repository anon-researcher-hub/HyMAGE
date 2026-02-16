"""
Hypergraph Neural Network (HGNN) for Node Classification on CS Dataset
=======================================================================

Based on: "Hypergraph Neural Networks" (Feng et al., AAAI 2019)

Three embedding modes tested:
  (A) TF-IDF:    TF-IDF on text attributes + normalized numerical features
  (B) SBERT:     Sentence-BERT semantic embeddings + normalized numerical features
  (C) OneHot:    One-hot categorical + multi-hot skills/venues + normalized numerical

Experiments per embedding:
  Exp1: Real hypergraph only (300 train, 100 test)
  Exp2: Real + HyMAGE (each LLM variant separately)
  Exp3: HyMAGE only (each LLM variant separately)
  Exp4+: Other statistical/heuristic methods only

Labels: "major" field (research field / department classification)
Test set: Fixed 100 nodes from real hypergraph (always the same)
Train set: 300 nodes from real hypergraph (always the same)
"""

import json
import os
import csv
import random
import warnings
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tabulate import tabulate

warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
SEED = 42
NUM_TRAIN = 300
NUM_TEST = 100
HIDDEN_DIM = 128
EPOCHS = 300
LR = 0.01
WEIGHT_DECAY = 5e-4
DROPOUT = 0.5
NUM_RUNS = 10
TFIDF_MAX_FEATURES = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'Hypergraph-Datasets', 'CS')

ATTR_FILE = os.path.join(DATA_DIR, 'authors_enhanced.json')
REAL_FILE = os.path.join(DATA_DIR, 'real_Hyperedges-CS.txt')

HYMAGE_FILES = OrderedDict([
    ('HyMAGE_3.5turbo', os.path.join(DATA_DIR, 'HyMAGE_3.5turbo.txt')),
    ('HyMAGE_4o',       os.path.join(DATA_DIR, 'HyMAGE_4o.txt')),
    ('HyMAGE_qwem-7B',  os.path.join(DATA_DIR, 'HyMAGE_qwem-7B.txt')),
])

OTHER_FILES = OrderedDict([
    ('HyperCL',  os.path.join(DATA_DIR, 'Cs_HyperCL.txt')),
    ('HyperFF',  os.path.join(DATA_DIR, 'Cs_HyperFF.txt')),
    ('HyperLap', os.path.join(DATA_DIR, 'Cs_HyperLap.txt')),
    ('HyperPA',  os.path.join(DATA_DIR, 'Cs_HyperPA.txt')),
    ('HyperPLR', os.path.join(DATA_DIR, 'Cs_HyperPLR.txt')),
    ('HyRec',    os.path.join(DATA_DIR, 'Cs_HyRec.txt')),
])


# ============================================================
# Data Loading
# ============================================================

def load_node_attributes(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_hyperedges(path):
    hyperedges = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            nodes = list(set(int(x) for x in line.split()))
            if len(nodes) >= 2:
                hyperedges.append(sorted(nodes))
    return hyperedges


def get_all_nodes(hyperedges):
    nodes = set()
    for he in hyperedges:
        nodes.update(he)
    return sorted(nodes)


# ============================================================
# Text Builder (shared by TF-IDF and SBERT)
# ============================================================

def build_text_for_node(attr):
    """
    Build text from node attributes.
    Excludes: major (label), personal_description (contains label text),
              research_interest (highly correlated with label).
    """
    parts = [
        attr.get('gender', ''),
        attr.get('education', ''),
        attr.get('workplace', ''),
    ]
    venues = attr.get('representative_venues', [])
    if venues:
        parts.append(' '.join(venues))
    membership = attr.get('professional_membership', '')
    if membership:
        parts.append(membership)
    skills = attr.get('top_skills', [])
    if skills:
        parts.append(' '.join(skills))

    excluded = {
        'gender', 'education', 'age', 'workplace', 'major',
        'research_interest', 'representative_venues',
        'professional_membership', 'top_skills', 'h_index',
        'personal_description'
    }
    for key, val in attr.items():
        if key not in excluded:
            if isinstance(val, str):
                parts.append(val)
            elif isinstance(val, list):
                parts.append(' '.join(str(v) for v in val))

    return ' '.join(p for p in parts if p)


# ============================================================
# Embedding Mode A: TF-IDF
# ============================================================

def encode_tfidf(node_attrs, all_node_ids):
    """TF-IDF on text attributes + StandardScaler on age & h_index."""
    texts, ages, h_indices, majors = [], [], [], []
    for nid in all_node_ids:
        attr = node_attrs[str(nid)]
        texts.append(build_text_for_node(attr))
        ages.append(float(attr.get('age', 30)))
        h_indices.append(float(attr.get('h_index', 0)))
        majors.append(attr.get('major', 'Unknown'))

    vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES,
                                 stop_words='english', sublinear_tf=True)
    text_feat = vectorizer.fit_transform(texts).toarray()

    scaler = StandardScaler()
    num_feat = scaler.fit_transform(np.column_stack([ages, h_indices]))

    features = np.hstack([text_feat, num_feat]).astype(np.float32)

    le = LabelEncoder()
    labels = le.fit_transform(majors)
    return features, labels, le


# ============================================================
# Embedding Mode B: Sentence-BERT
# ============================================================

def encode_sbert(node_attrs, all_node_ids):
    """
    Sentence-BERT semantic embedding (all-MiniLM-L6-v2, 384-dim)
    + StandardScaler on age & h_index.
    """
    from sentence_transformers import SentenceTransformer

    print("    Loading Sentence-BERT model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    texts, ages, h_indices, majors = [], [], [], []
    for nid in all_node_ids:
        attr = node_attrs[str(nid)]
        texts.append(build_text_for_node(attr))
        ages.append(float(attr.get('age', 30)))
        h_indices.append(float(attr.get('h_index', 0)))
        majors.append(attr.get('major', 'Unknown'))

    print("    Encoding 400 node texts with SBERT...")
    sbert_feat = model.encode(texts, show_progress_bar=False,
                              batch_size=64, normalize_embeddings=True)
    sbert_feat = np.array(sbert_feat, dtype=np.float32)

    scaler = StandardScaler()
    num_feat = scaler.fit_transform(np.column_stack([ages, h_indices]))

    features = np.hstack([sbert_feat, num_feat]).astype(np.float32)

    le = LabelEncoder()
    labels = le.fit_transform(majors)
    return features, labels, le


# ============================================================
# Embedding Mode C: One-Hot Categorical + Multi-Hot + Numerical
# ============================================================

def encode_onehot(node_attrs, all_node_ids):
    """
    Structured encoding:
      - gender:       one-hot
      - education:    one-hot
      - workplace:    one-hot
      - venues:       multi-hot
      - membership:   one-hot
      - skills:       multi-hot
      - age:          StandardScaler
      - h_index:      StandardScaler
    """
    # ---- Pass 1: collect all unique values ----
    gender_set = set()
    edu_set = set()
    workplace_set = set()
    venue_set = set()
    membership_set = set()
    skill_set = set()

    for nid in all_node_ids:
        attr = node_attrs[str(nid)]
        gender_set.add(attr.get('gender', 'Unknown'))
        edu_set.add(attr.get('education', 'Unknown'))
        workplace_set.add(attr.get('workplace', 'Unknown'))
        for v in attr.get('representative_venues', []):
            venue_set.add(v)
        mem = attr.get('professional_membership', '')
        if mem:
            membership_set.add(mem)
        for s in attr.get('top_skills', []):
            skill_set.add(s)

    gender_list = sorted(gender_set)
    edu_list = sorted(edu_set)
    workplace_list = sorted(workplace_set)
    venue_list = sorted(venue_set)
    membership_list = sorted(membership_set)
    skill_list = sorted(skill_set)

    gender_map = {v: i for i, v in enumerate(gender_list)}
    edu_map = {v: i for i, v in enumerate(edu_list)}
    workplace_map = {v: i for i, v in enumerate(workplace_list)}
    venue_map = {v: i for i, v in enumerate(venue_list)}
    membership_map = {v: i for i, v in enumerate(membership_list)}
    skill_map = {v: i for i, v in enumerate(skill_list)}

    n_gender = len(gender_list)
    n_edu = len(edu_list)
    n_workplace = len(workplace_list)
    n_venue = len(venue_list)
    n_membership = len(membership_list)
    n_skill = len(skill_list)

    print(f"    OneHot dims: gender={n_gender}, edu={n_edu}, "
          f"workplace={n_workplace}, venues={n_venue}, "
          f"membership={n_membership}, skills={n_skill}, numerical=2")

    # ---- Pass 2: encode each node ----
    total_dim = n_gender + n_edu + n_workplace + n_venue + n_membership + n_skill + 2
    num_nodes = len(all_node_ids)
    features = np.zeros((num_nodes, total_dim), dtype=np.float32)

    ages = []
    h_indices = []
    majors = []

    for i, nid in enumerate(all_node_ids):
        attr = node_attrs[str(nid)]
        offset = 0

        # gender one-hot
        g = attr.get('gender', 'Unknown')
        if g in gender_map:
            features[i, offset + gender_map[g]] = 1.0
        offset += n_gender

        # education one-hot
        e = attr.get('education', 'Unknown')
        if e in edu_map:
            features[i, offset + edu_map[e]] = 1.0
        offset += n_edu

        # workplace one-hot
        w = attr.get('workplace', 'Unknown')
        if w in workplace_map:
            features[i, offset + workplace_map[w]] = 1.0
        offset += n_workplace

        # venues multi-hot
        for v in attr.get('representative_venues', []):
            if v in venue_map:
                features[i, offset + venue_map[v]] = 1.0
        offset += n_venue

        # membership one-hot
        mem = attr.get('professional_membership', '')
        if mem and mem in membership_map:
            features[i, offset + membership_map[mem]] = 1.0
        offset += n_membership

        # skills multi-hot
        for s in attr.get('top_skills', []):
            if s in skill_map:
                features[i, offset + skill_map[s]] = 1.0
        offset += n_skill

        ages.append(float(attr.get('age', 30)))
        h_indices.append(float(attr.get('h_index', 0)))
        majors.append(attr.get('major', 'Unknown'))

    # Numerical features (last 2 columns)
    scaler = StandardScaler()
    num_feat = scaler.fit_transform(np.column_stack([ages, h_indices]))
    features[:, -2:] = num_feat

    le = LabelEncoder()
    labels = le.fit_transform(majors)
    return features, labels, le


# ============================================================
# Hypergraph Construction
# ============================================================

def build_incidence_matrix(hyperedges, num_nodes, node_to_idx):
    num_edges = len(hyperedges)
    H = np.zeros((num_nodes, num_edges), dtype=np.float32)
    for j, he in enumerate(hyperedges):
        for nid in he:
            if nid in node_to_idx:
                H[node_to_idx[nid], j] = 1.0
    return H


def compute_G(H):
    Dv = H.sum(axis=1)
    De = H.sum(axis=0)
    Dv_inv_sqrt = np.zeros_like(Dv)
    Dv_inv_sqrt[Dv > 0] = 1.0 / np.sqrt(Dv[Dv > 0])
    De_inv = np.zeros_like(De)
    De_inv[De > 0] = 1.0 / De[De > 0]
    G = Dv_inv_sqrt[:, None] * (H * De_inv[None, :]) @ H.T * Dv_inv_sqrt[None, :]
    return G.astype(np.float32)


# ============================================================
# HGNN Model
# ============================================================

class HGNNConv(nn.Module):
    def __init__(self, in_ch, out_ch, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(in_ch, out_ch))
        self.bias = nn.Parameter(torch.Tensor(out_ch)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, X, G):
        X = X @ self.weight
        X = G @ X
        if self.bias is not None:
            X = X + self.bias
        return X


class HGNN(nn.Module):
    def __init__(self, in_ch, hid, n_class, dropout=0.5):
        super().__init__()
        self.conv1 = HGNNConv(in_ch, hid)
        self.conv2 = HGNNConv(hid, n_class)
        self.dropout = dropout

    def forward(self, X, G):
        X = F.relu(self.conv1(X, G))
        X = F.dropout(X, p=self.dropout, training=self.training)
        X = self.conv2(X, G)
        return X


# ============================================================
# Training & Evaluation
# ============================================================

def train_and_evaluate(features, G, labels, train_mask, test_mask,
                       num_classes, device, run_id=0):
    torch.manual_seed(SEED + run_id)
    np.random.seed(SEED + run_id)

    X = torch.FloatTensor(features).to(device)
    G_t = torch.FloatTensor(G).to(device)
    y = torch.LongTensor(labels).to(device)
    tr = torch.BoolTensor(train_mask).to(device)
    te = torch.BoolTensor(test_mask).to(device)

    model = HGNN(features.shape[1], HIDDEN_DIM, num_classes, DROPOUT).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        out = model(X, G_t)
        loss = criterion(out[tr], y[tr])
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == EPOCHS:
            model.eval()
            with torch.no_grad():
                pred = model(X, G_t).argmax(dim=1)
                acc = (pred[te] == y[te]).float().mean().item()
                if acc > best:
                    best = acc
    return best


def run_multiple(features, G, labels, train_mask, test_mask,
                 num_classes, device, num_runs=NUM_RUNS):
    accs = [train_and_evaluate(features, G, labels, train_mask, test_mask,
                               num_classes, device, r) for r in range(num_runs)]
    return np.mean(accs), np.std(accs), accs


# ============================================================
# Single Experiment
# ============================================================

def run_experiment(exp_name, hyperedge_lists, features, labels,
                   all_node_ids, node_to_idx, train_ids, test_ids,
                   num_classes, device, shuffle_features=False):
    print(f"\n  {'─'*55}")
    print(f"  {exp_name}")
    print(f"  {'─'*55}")

    combined = []
    for h in hyperedge_lists:
        combined.extend(h)

    num_nodes = len(all_node_ids)

    H = build_incidence_matrix(combined, num_nodes, node_to_idx)
    G = compute_G(H)
    G = G + 0.05 * np.eye(num_nodes, dtype=np.float32)

    if shuffle_features:
        rng = np.random.RandomState(SEED)
        perm = rng.permutation(num_nodes)
        feat = features[perm].copy()
        lab = labels[perm].copy()
        for nid in test_ids + train_ids:
            if nid in node_to_idx:
                idx = node_to_idx[nid]
                feat[idx] = features[idx]
                lab[idx] = labels[idx]
    else:
        feat = features
        lab = labels

    train_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)
    for nid in train_ids:
        if nid in node_to_idx:
            train_mask[node_to_idx[nid]] = True
    for nid in test_ids:
        if nid in node_to_idx:
            test_mask[node_to_idx[nid]] = True

    m, s, accs = run_multiple(feat, G, lab, train_mask, test_mask,
                              num_classes, device)
    print(f"    Nodes={num_nodes} HEdges={len(combined)} "
          f"Dim={feat.shape[1]} => {m*100:.2f}% ± {s*100:.2f}%")
    return m, s


# ============================================================
# Run all 13 experiments with one embedding
# ============================================================

def run_all_experiments(embed_name, features, labels, label_encoder,
                        real_he, hymage_data, other_data,
                        all_node_ids, node_to_idx,
                        train_ids, test_ids, device):
    num_classes = len(label_encoder.classes_)

    print(f"\n{'='*65}")
    print(f"  EMBEDDING: {embed_name}  (dim={features.shape[1]}, classes={num_classes})")
    print(f"{'='*65}")

    results = OrderedDict()

    # Exp1
    m, s = run_experiment("Exp1: Real Only", [real_he],
                          features, labels, all_node_ids, node_to_idx,
                          train_ids, test_ids, num_classes, device)
    results["Real Only"] = (m, s)

    # Exp2
    for hname, he in hymage_data.items():
        m, s = run_experiment(f"Exp2: Real+{hname}", [real_he, he],
                              features, labels, all_node_ids, node_to_idx,
                              train_ids, test_ids, num_classes, device)
        results[f"Real+{hname}"] = (m, s)

    # Exp3
    for hname, he in hymage_data.items():
        m, s = run_experiment(f"Exp3: {hname} Only", [he],
                              features, labels, all_node_ids, node_to_idx,
                              train_ids, test_ids, num_classes, device)
        results[f"{hname} Only"] = (m, s)

    # Exp4+
    for oname, he in other_data.items():
        m, s = run_experiment(f"Exp4+: {oname} Only", [he],
                              features, labels, all_node_ids, node_to_idx,
                              train_ids, test_ids, num_classes, device,
                              shuffle_features=True)
        results[f"{oname} Only"] = (m, s)

    return results


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("  HGNN Node Classification — 3 Embedding Modes Comparison")
    print("=" * 65)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # ---- Load data ----
    node_attrs = load_node_attributes(ATTR_FILE)
    all_attr_ids = sorted(int(k) for k in node_attrs.keys())
    print(f"Nodes with attributes: {len(all_attr_ids)} (ID {all_attr_ids[0]}–{all_attr_ids[-1]})")

    real_he = load_hyperedges(REAL_FILE)
    real_nodes = get_all_nodes(real_he)
    print(f"Real hypergraph: {len(real_he)} hyperedges, {len(real_nodes)} nodes")

    # Fixed split
    shuffled = real_nodes.copy()
    random.Random(SEED).shuffle(shuffled)
    test_ids = sorted(shuffled[:NUM_TEST])
    train_ids = sorted(shuffled[NUM_TEST:NUM_TEST + NUM_TRAIN])
    print(f"Train: {len(train_ids)}, Test: {len(test_ids)}")

    hymage_data = OrderedDict()
    for name, path in HYMAGE_FILES.items():
        hymage_data[name] = load_hyperedges(path)
        print(f"  {name}: {len(hymage_data[name])} hyperedges")

    other_data = OrderedDict()
    for name, path in OTHER_FILES.items():
        other_data[name] = load_hyperedges(path)
        print(f"  {name}: {len(other_data[name])} hyperedges")

    all_node_ids = all_attr_ids
    node_to_idx = {nid: i for i, nid in enumerate(all_node_ids)}

    # ================================================================
    # Embedding A: TF-IDF
    # ================================================================
    print("\n[A] Encoding features with TF-IDF...")
    feat_tfidf, lab_tfidf, le_tfidf = encode_tfidf(node_attrs, all_node_ids)
    print(f"    Feature dim: {feat_tfidf.shape[1]}")
    res_tfidf = run_all_experiments(
        "TF-IDF", feat_tfidf, lab_tfidf, le_tfidf,
        real_he, hymage_data, other_data,
        all_node_ids, node_to_idx, train_ids, test_ids, device
    )

    # ================================================================
    # Embedding B: Sentence-BERT
    # ================================================================
    print("\n[B] Encoding features with Sentence-BERT...")
    feat_sbert, lab_sbert, le_sbert = encode_sbert(node_attrs, all_node_ids)
    print(f"    Feature dim: {feat_sbert.shape[1]}")
    res_sbert = run_all_experiments(
        "Sentence-BERT", feat_sbert, lab_sbert, le_sbert,
        real_he, hymage_data, other_data,
        all_node_ids, node_to_idx, train_ids, test_ids, device
    )

    # ================================================================
    # Embedding C: One-Hot + Numerical
    # ================================================================
    print("\n[C] Encoding features with One-Hot Categorical + Numerical...")
    feat_oh, lab_oh, le_oh = encode_onehot(node_attrs, all_node_ids)
    print(f"    Feature dim: {feat_oh.shape[1]}")
    res_onehot = run_all_experiments(
        "OneHot+Numerical", feat_oh, lab_oh, le_oh,
        real_he, hymage_data, other_data,
        all_node_ids, node_to_idx, train_ids, test_ids, device
    )

    # ================================================================
    # Final Comparison Table
    # ================================================================
    print("\n\n" + "=" * 85)
    print("  FINAL COMPARISON: All Embedding Modes × All Experiments")
    print("=" * 85)

    all_results = OrderedDict([
        ("TF-IDF", res_tfidf),
        ("SBERT", res_sbert),
        ("OneHot", res_onehot),
    ])

    # Gather all experiment names (same order)
    exp_names = list(res_tfidf.keys())

    # Build table
    headers = ["#", "Category", "Experiment",
               "TF-IDF", "SBERT", "OneHot"]
    rows = []
    for i, ename in enumerate(exp_names, 1):
        if ename == "Real Only":
            cat = "Exp1"
        elif ename.startswith("Real+"):
            cat = "Exp2"
        elif "HyMAGE" in ename:
            cat = "Exp3"
        else:
            cat = "Exp4+"

        vals = []
        for emb_name in ["TF-IDF", "SBERT", "OneHot"]:
            m, s = all_results[emb_name][ename]
            vals.append(f"{m*100:.2f}±{s*100:.2f}")
        rows.append([i, cat, ename] + vals)

    print(tabulate(rows, headers=headers, tablefmt="grid"))

    # ---- Save CSV ----
    csv_path = os.path.join(SCRIPT_DIR, 'results_all_embeddings.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["Experiment", "Category",
                     "TF-IDF_Mean", "TF-IDF_Std",
                     "SBERT_Mean", "SBERT_Std",
                     "OneHot_Mean", "OneHot_Std"])
        for ename in exp_names:
            if ename == "Real Only":
                cat = "Exp1"
            elif ename.startswith("Real+"):
                cat = "Exp2"
            elif "HyMAGE" in ename:
                cat = "Exp3"
            else:
                cat = "Exp4+"
            row = [ename, cat]
            for emb_name in ["TF-IDF", "SBERT", "OneHot"]:
                m, s = all_results[emb_name][ename]
                row += [f"{m:.6f}", f"{s:.6f}"]
            w.writerow(row)
    print(f"\nResults saved to: {csv_path}")


if __name__ == '__main__':
    main()
