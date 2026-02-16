"""Hypergraph influence maximization with multiple diffusion models and seed strategies."""

import os, sys, argparse, random, json, time, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from typing import List, Dict, Set, Optional
from datetime import datetime

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass


class Hypergraph:
    """Hypergraph with pre-computed adjacency for efficient diffusion."""

    def __init__(self):
        self.hyperedges: List[List[int]] = []
        self.nodes: Set[int] = set()
        self.node_to_edges: Dict[int, List[int]] = defaultdict(list)
        self._edge_sizes: List[int] = []
        self._node_degree: Dict[int, int] = {}
        self._mean_degree: float = 0.0

    @classmethod
    def from_file(cls, filepath: str) -> 'Hypergraph':
        hg = cls()
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    nodes = list(map(int, line.split()))
                except ValueError:
                    continue
                if nodes:
                    eidx = len(hg.hyperedges)
                    hg.hyperedges.append(nodes)
                    hg._edge_sizes.append(len(nodes))
                    for n in nodes:
                        hg.nodes.add(n)
                        hg.node_to_edges[n].append(eidx)
        for n in hg.nodes:
            hg._node_degree[n] = len(hg.node_to_edges[n])
        total = sum(hg._edge_sizes)
        hg._mean_degree = total / max(len(hg.nodes), 1)
        return hg

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.hyperedges)

    @property
    def mean_degree(self) -> float:
        return self._mean_degree

    def degree(self, node: int) -> int:
        return self._node_degree.get(node, 0)

    def summary(self) -> str:
        s = self._edge_sizes
        if not s:
            return f"  |V|={self.num_nodes}, |E|=0 (empty)"
        return (f"  |V|={self.num_nodes}, |E|={self.num_edges}, "
                f"edge_size: [{min(s)},{max(s)}] avg={np.mean(s):.1f}, "
                f"mean_deg={self._mean_degree:.1f}")

    def auto_ic_prob(self) -> float:
        """Adaptive IC activation probability based on average edge size."""
        avg_es = np.mean(self._edge_sizes) if self._edge_sizes else 2.0
        p = min(0.95, 0.4 + 0.06 * (avg_es - 2))
        return max(0.3, p)


# ==================== Diffusion Models ====================

def ic_diffusion(hg: Hypergraph, seeds: Set[int], p: float,
                 mc_rounds: int = 100) -> float:
    """Hypergraph Independent Cascade (HIC) with AND co-activation."""
    total = 0
    ne = hg.node_to_edges
    edges = hg.hyperedges
    esizes = hg._edge_sizes
    num_edges = len(edges)

    for _ in range(mc_rounds):
        active = set(seeds)
        edge_ac = [0] * num_edges
        for s in seeds:
            for eidx in ne.get(s, []):
                edge_ac[eidx] += 1

        ready = set()
        for s in seeds:
            for eidx in ne.get(s, []):
                if esizes[eidx] > 1 and edge_ac[eidx] == esizes[eidx] - 1:
                    ready.add(eidx)

        attempted = set()
        while ready:
            newly = []
            for eidx in ready:
                es = esizes[eidx]
                if es <= 1 or edge_ac[eidx] < es - 1:
                    continue
                for v in edges[eidx]:
                    if v not in active:
                        key = (eidx, v)
                        if key not in attempted:
                            attempted.add(key)
                            if random.random() < p:
                                newly.append(v)
                        break

            if not newly:
                break
            ready = set()
            for v in newly:
                if v in active:
                    continue
                active.add(v)
                for eidx in ne.get(v, []):
                    edge_ac[eidx] += 1
                    if esizes[eidx] > 1 and edge_ac[eidx] == esizes[eidx] - 1:
                        ready.add(eidx)

        total += len(active)
    return total / mc_rounds


def wc_diffusion(hg: Hypergraph, seeds: Set[int],
                 mc_rounds: int = 100) -> float:
    """Weighted Cascade on hypergraph (clique-expansion style)."""
    total = 0
    ne = hg.node_to_edges
    edges = hg.hyperedges
    esizes = hg._edge_sizes
    nd = hg._node_degree

    for _ in range(mc_rounds):
        active = set(seeds)
        frontier = list(seeds)
        while frontier:
            nf = []
            for u in frontier:
                for eidx in ne.get(u, []):
                    es = esizes[eidx]
                    if es <= 1:
                        continue
                    for v in edges[eidx]:
                        if v not in active:
                            prob = 1.0 / (max(nd.get(v, 1), 1) * (es - 1))
                            if random.random() < prob:
                                active.add(v)
                                nf.append(v)
            frontier = nf
        total += len(active)
    return total / mc_rounds


def lt_diffusion(hg: Hypergraph, seeds: Set[int],
                 mc_rounds: int = 100, theta_max: float = 0.14) -> float:
    """Hypergraph Linear Threshold (HLT) with complex contagion."""
    total = 0
    ne = hg.node_to_edges
    edges = hg.hyperedges
    esizes = hg._edge_sizes
    nd = hg._node_degree
    num_edges = len(edges)

    for _ in range(mc_rounds):
        thresholds = {n: random.uniform(0, theta_max) for n in hg.nodes}
        active = set(seeds)
        edge_ac = [0] * num_edges
        for s in seeds:
            for eidx in ne.get(s, []):
                edge_ac[eidx] += 1

        candidates = set()
        for s in seeds:
            for eidx in ne.get(s, []):
                for v in edges[eidx]:
                    if v not in active:
                        candidates.add(v)

        while candidates:
            new_active = []
            for v in candidates:
                if v in active:
                    continue
                dv = nd.get(v, 0)
                if dv == 0:
                    continue
                influence = 0.0
                for eidx in ne.get(v, []):
                    es = esizes[eidx]
                    if es <= 1:
                        continue
                    influence += edge_ac[eidx] / es
                influence /= dv
                if influence >= thresholds[v]:
                    new_active.append(v)

            if not new_active:
                break
            nc = set()
            for v in new_active:
                active.add(v)
                for eidx in ne.get(v, []):
                    edge_ac[eidx] += 1
                    for u in edges[eidx]:
                        if u not in active:
                            nc.add(u)
            candidates = nc

        total += len(active)
    return total / mc_rounds


ALL_MODELS_ORDER = ['LT', 'IC', 'WC']
ALL_MODELS = {
    'IC': {'func': ic_diffusion, 'name': 'Hypergraph IC (HIC)'},
    'WC': {'func': wc_diffusion, 'name': 'Weighted Cascade (WC)'},
    'LT': {'func': lt_diffusion, 'name': 'Hypergraph LT (HLT)'},
}
MODELS_ORDER = list(ALL_MODELS_ORDER)
MODELS = dict(ALL_MODELS)


# ==================== Seed Selection Strategies ====================

def select_random(hg: Hypergraph, k: int) -> List[int]:
    return random.sample(list(hg.nodes), min(k, hg.num_nodes))


def select_degree(hg: Hypergraph, k: int) -> List[int]:
    return sorted(hg.nodes, key=lambda n: (-hg.degree(n), n))[:k]


def select_pagerank(hg: Hypergraph, k: int, alpha: float = 0.85,
                    max_iter: int = 80, tol: float = 1e-6) -> List[int]:
    nodes = sorted(hg.nodes)
    n = len(nodes)
    if n == 0:
        return []
    idx = {nd: i for i, nd in enumerate(nodes)}
    out_w = np.zeros(n)
    adj = defaultdict(float)
    for edge in hg.hyperedges:
        if len(edge) <= 1:
            continue
        w = 1.0 / (len(edge) - 1)
        for u in edge:
            ui = idx[u]
            for v in edge:
                if u != v:
                    vi = idx[v]
                    adj[(ui, vi)] += w
                    out_w[ui] += w
    pr = np.ones(n) / n
    for _ in range(max_iter):
        new_pr = np.full(n, (1 - alpha) / n)
        for (i, j), w in adj.items():
            if out_w[i] > 0:
                new_pr[j] += alpha * pr[i] * w / out_w[i]
        if np.sum(np.abs(new_pr - pr)) < tol:
            break
        pr = new_pr
    ranked = sorted(range(n), key=lambda i: -pr[i])
    return [nodes[i] for i in ranked[:k]]


def _build_clique_adj(hg: Hypergraph) -> Dict[int, Set[int]]:
    adj: Dict[int, Set[int]] = defaultdict(set)
    for edge in hg.hyperedges:
        for i, u in enumerate(edge):
            for v in edge[i+1:]:
                adj[u].add(v)
                adj[v].add(u)
    return adj


def select_betweenness(hg: Hypergraph, k: int) -> List[int]:
    """Betweenness centrality seed selection (Brandes algorithm on clique expansion)."""
    adj = _build_clique_adj(hg)
    nodes = sorted(hg.nodes)
    bc = {v: 0.0 for v in nodes}
    for s in nodes:
        S = []
        P = {w: [] for w in nodes}
        sigma = {w: 0 for w in nodes}
        sigma[s] = 1
        d = {w: -1 for w in nodes}
        d[s] = 0
        Q = [s]
        qi = 0
        while qi < len(Q):
            v = Q[qi]; qi += 1
            S.append(v)
            for w in adj.get(v, set()):
                if d[w] < 0:
                    Q.append(w)
                    d[w] = d[v] + 1
                if d[w] == d[v] + 1:
                    sigma[w] += sigma[v]
                    P[w].append(v)
        delta = {w: 0.0 for w in nodes}
        while S:
            w = S.pop()
            for v in P[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w])
            if w != s:
                bc[w] += delta[w]
    for v in bc:
        bc[v] /= 2.0
    return sorted(nodes, key=lambda v: (-bc[v], v))[:k]


def select_closeness(hg: Hypergraph, k: int) -> List[int]:
    """Closeness centrality seed selection on clique expansion."""
    adj = _build_clique_adj(hg)
    nodes = sorted(hg.nodes)
    cc = {}
    for s in nodes:
        d = {s: 0}
        Q = [s]
        qi = 0
        while qi < len(Q):
            v = Q[qi]; qi += 1
            for w in adj.get(v, set()):
                if w not in d:
                    d[w] = d[v] + 1
                    Q.append(w)
        total_dist = sum(d.values())
        reachable = len(d) - 1
        cc[s] = reachable / total_dist if reachable > 0 and total_dist > 0 else 0.0
    return sorted(nodes, key=lambda v: (-cc[v], v))[:k]


def select_greedy(hg: Hypergraph, max_k: int, model_func,
                  mc_rounds: int = 5, **kw) -> List[int]:
    nodes = list(hg.nodes)
    ordered = []
    selected = set()
    for _ in range(max_k):
        best_n, best_s = None, -1
        for node in nodes:
            if node in selected:
                continue
            s = model_func(hg, selected | {node}, mc_rounds=mc_rounds, **kw)
            if s > best_s:
                best_s = s
                best_n = node
        if best_n is not None:
            selected.add(best_n)
            ordered.append(best_n)
    return ordered


STRATEGIES = {
    'Random':      {'color': '#2196F3', 'marker': 'o'},
    'Degree':      {'color': '#4CAF50', 'marker': 's'},
    'PageRank':    {'color': '#FF9800', 'marker': '^'},
    'Betweenness': {'color': '#9C27B0', 'marker': 'v'},
    'Closeness':   {'color': '#00BCD4', 'marker': 'D'},
    'Greedy':      {'color': '#F44336', 'marker': 'p'},
}


# ==================== Experiment ====================

def run_experiment(hg: Hypergraph, k_values: List[int], mc: int,
                   ic_prob: float, skip_greedy: bool,
                   greedy_mc: int = 5, rand_repeat: int = 3,
                   strategies: Optional[List[str]] = None,
                   lt_theta: float = 0.14) -> Dict:
    k_values = [k for k in k_values if k <= hg.num_nodes]
    seed_max_k = min(max((k for k in k_values if k > 0), default=0), hg.num_nodes)

    if strategies is None:
        strategies = ['Random', 'Degree', 'PageRank']
        if not skip_greedy:
            strategies.append('Greedy')

    deg_seeds, pr_seeds, bt_seeds, cl_seeds = [], [], [], []
    if seed_max_k > 0:
        if 'Degree' in strategies:
            deg_seeds = select_degree(hg, seed_max_k)
        if 'PageRank' in strategies:
            pr_seeds = select_pagerank(hg, seed_max_k)
        if 'Betweenness' in strategies:
            print(f"    [Betweenness] computing...", end="", flush=True)
            t0 = time.time()
            bt_seeds = select_betweenness(hg, seed_max_k)
            print(f" {time.time()-t0:.1f}s")
        if 'Closeness' in strategies:
            print(f"    [Closeness] computing...", end="", flush=True)
            t0 = time.time()
            cl_seeds = select_closeness(hg, seed_max_k)
            print(f" {time.time()-t0:.1f}s")

    auto_p = hg.auto_ic_prob()
    actual_ic_prob = ic_prob if ic_prob > 0 else auto_p
    if 'IC' in MODELS_ORDER:
        print(f"    [IC] auto_prob={auto_p:.4f}, using={actual_ic_prob:.4f}")
    if 'LT' in MODELS_ORDER:
        print(f"    [LT] theta_max={lt_theta:.4f}")

    model_params = {
        'IC': {'p': actual_ic_prob, 'mc_rounds': mc},
        'WC': {'mc_rounds': mc},
        'LT': {'mc_rounds': mc, 'theta_max': lt_theta},
    }

    greedy_seeds = {}
    if 'Greedy' in strategies:
        for mk in MODELS_ORDER:
            func = MODELS[mk]['func']
            params = model_params[mk].copy()
            params['mc_rounds'] = greedy_mc
            print(f"    [Greedy-{mk}] computing...", end="", flush=True)
            t0 = time.time()
            greedy_seeds[mk] = select_greedy(hg, seed_max_k, func, **params)
            print(f" {time.time()-t0:.1f}s")

    results = {}
    for mk in MODELS_ORDER:
        func = MODELS[mk]['func']
        params = model_params[mk].copy()
        model_name = MODELS[mk]['name']
        print(f"    [{mk}] {model_name}")
        results[mk] = {}

        for sn in strategies:
            results[mk][sn] = {}
            t0 = time.time()
            for k in k_values:
                if k == 0:
                    sp = 0.0
                elif sn == 'Random':
                    vals = [func(hg, set(select_random(hg, k)), **params)
                            for _ in range(rand_repeat)]
                    sp = np.mean(vals)
                elif sn == 'Degree':
                    sp = func(hg, set(deg_seeds[:k]), **params)
                elif sn == 'PageRank':
                    sp = func(hg, set(pr_seeds[:k]), **params)
                elif sn == 'Betweenness':
                    sp = func(hg, set(bt_seeds[:k]), **params)
                elif sn == 'Closeness':
                    sp = func(hg, set(cl_seeds[:k]), **params)
                elif sn == 'Greedy':
                    g = greedy_seeds.get(mk, [])
                    sp = func(hg, set(g[:min(k, len(g))]), **params)
                else:
                    sp = 0.0
                results[mk][sn][k] = round(sp, 2)
            dt = time.time() - t0
            vals_str = " ".join(f"{k}:{results[mk][sn][k]:.0f}" for k in k_values)
            print(f"      {sn:10s} ({dt:5.1f}s) [{vals_str}]")

    return results, actual_ic_prob


# ==================== Visualization ====================

def plot_single(results, out_dir, fname, k_vals, num_nodes):
    mks = [m for m in MODELS_ORDER if m in results]
    fig, axes = plt.subplots(1, len(mks), figsize=(6*len(mks), 5))
    if len(mks) == 1:
        axes = [axes]
    fig.suptitle(f'Influence Spread - {os.path.splitext(fname)[0]}\n(|V|={num_nodes})',
                 fontsize=13, fontweight='bold', y=1.02)
    for i, mk in enumerate(mks):
        ax = axes[i]
        for sn in results[mk]:
            si = STRATEGIES[sn]
            ks = sorted(results[mk][sn].keys())
            sp = [results[mk][sn][k] for k in ks]
            ax.plot(ks, sp, color=si['color'], marker=si['marker'],
                    ms=6, lw=2, label=sn, alpha=0.9)
        ax.set_xlabel('Seed Set Size (k)', fontsize=11)
        ax.set_ylabel('Influence Spread', fontsize=11)
        ax.set_title(MODELS[mk]['name'], fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    plt.tight_layout()
    p = os.path.join(out_dir, f'{os.path.splitext(fname)[0]}_influence.png')
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    [plot] {p}")


def plot_all_in_one(all_results, out_dir, k_vals):
    mks = list(MODELS_ORDER)
    fnames = list(all_results.keys())
    if len(fnames) < 2:
        return
    fig, axes = plt.subplots(1, len(mks), figsize=(7*len(mks), 6))
    if len(mks) == 1:
        axes = [axes]
    linestyles = ['-', '--', '-.', ':', (0,(3,1,1,1)), (0,(5,2)), (0,(1,1))]
    markers = ['o', 's', '^', 'D', 'v', 'p', '*']
    for mi, mk in enumerate(mks):
        ax = axes[mi]
        for fi, fn in enumerate(fnames):
            if mk not in all_results[fn]['results']:
                continue
            md = all_results[fn]['results'][mk]
            short = os.path.splitext(fn)[0][:22]
            ls = linestyles[fi % len(linestyles)]
            mk_idx = markers[fi % len(markers)]
            for sn in ['Degree', 'PageRank', 'Random']:
                if sn not in md:
                    continue
                si = STRATEGIES[sn]
                ks = sorted(md[sn].keys())
                sp = [md[sn][k] for k in ks]
                ax.plot(ks, sp, color=si['color'], linestyle=ls,
                        marker=mk_idx, ms=4, lw=1.5,
                        label=f'{short}-{sn}', alpha=0.8)
        ax.set_xlabel('Seed Set Size (k)', fontsize=11)
        ax.set_ylabel('Influence Spread', fontsize=11)
        ax.set_title(f'{MODELS[mk]["name"]} - All Datasets', fontsize=12, fontweight='bold')
        ax.legend(fontsize=6, loc='upper left', ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    plt.tight_layout()
    p = os.path.join(out_dir, 'all_datasets_comparison.png')
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [plot] {p}")


def plot_accuracy_vs_real(all_results, out_dir, real_key, k_vals):
    if real_key not in all_results:
        return
    real_data = all_results[real_key]['results']
    synth_fnames = [f for f in all_results if f != real_key]
    if not synth_fnames:
        return
    mks = [m for m in MODELS_ORDER if m in real_data]
    strats = ['Degree', 'PageRank', 'Random']
    line_styles = ['-', '--', '-.', ':', (0,(3,1,1,1)), (0,(5,2))]

    fig, axes = plt.subplots(1, len(mks), figsize=(7*len(mks), 6))
    if len(mks) == 1:
        axes = [axes]
    for mi, mk in enumerate(mks):
        ax = axes[mi]
        if mk not in real_data:
            continue
        for fi, fn in enumerate(synth_fnames):
            if mk not in all_results[fn]['results']:
                continue
            short = os.path.splitext(fn)[0][:20]
            ls = line_styles[fi % len(line_styles)]
            for sn in strats:
                if sn not in real_data[mk] or sn not in all_results[fn]['results'][mk]:
                    continue
                ks = sorted(real_data[mk][sn].keys())
                accs, valid_ks = [], []
                for k in ks:
                    rv = real_data[mk][sn].get(k, 0)
                    sv = all_results[fn]['results'][mk][sn].get(k, 0)
                    if rv > 0:
                        a = max(0, (1 - abs(rv - sv) / rv)) * 100
                        accs.append(a); valid_ks.append(k)
                if valid_ks:
                    si = STRATEGIES[sn]
                    ax.plot(valid_ks, accs, color=si['color'], linestyle=ls,
                           marker=si['marker'], ms=4, lw=1.5,
                           label=f'{short}-{sn}', alpha=0.85)
        ax.set_xlabel('Seed Set Size (k)', fontsize=11)
        ax.set_ylabel('Accuracy (%)', fontsize=11)
        ax.set_title(f'{MODELS[mk]["name"]} - Accuracy vs Real', fontsize=12, fontweight='bold')
        ax.set_ylim(0, 105)
        ax.axhline(y=100, color='red', linestyle='--', alpha=0.3)
        ax.legend(fontsize=6, loc='lower right', ncol=2)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = os.path.join(out_dir, 'accuracy_vs_real.png')
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [plot] {p}")


def plot_heatmap(all_results, out_dir, k_vals):
    fnames = list(all_results.keys())
    if len(fnames) < 2:
        return
    mid_k = k_vals[len(k_vals)//2]
    for mk in MODELS_ORDER:
        strats = []
        for fn in fnames:
            if mk in all_results[fn]['results']:
                strats = list(all_results[fn]['results'][mk].keys())
                break
        if not strats:
            continue
        data, ylabels = [], []
        for fn in fnames:
            short = os.path.splitext(fn)[0][:25]
            ylabels.append(short)
            row = [all_results[fn]['results'].get(mk, {}).get(s, {}).get(mid_k, 0) for s in strats]
            data.append(row)
        data = np.array(data)
        fig, ax = plt.subplots(figsize=(max(6, len(strats)*1.8), max(4, len(fnames)*0.7)))
        im = ax.imshow(data, cmap='YlOrRd', aspect='auto')
        ax.set_xticks(range(len(strats))); ax.set_xticklabels(strats, fontsize=10)
        ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels, fontsize=9)
        for i in range(len(ylabels)):
            for j in range(len(strats)):
                ax.text(j, i, f'{data[i,j]:.0f}', ha='center', va='center', fontsize=8,
                       color='white' if data[i,j] > data.max()*0.6 else 'black')
        ax.set_title(f'{MODELS[mk]["name"]} - Spread at k={mid_k}', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Influence Spread')
        plt.tight_layout()
        p = os.path.join(out_dir, f'heatmap_{mk}_k{mid_k}.png')
        fig.savefig(p, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  [plot] {p}")


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="Hypergraph Influence Maximization")
    parser.add_argument("input_dir", type=str, help="Directory containing .txt hypergraph files")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--k_values", type=int, nargs='+', default=[1, 5, 10, 15, 20, 30, 50])
    parser.add_argument("--k_pct", type=float, nargs='+', default=None,
                        help="Seed set as percentage of nodes (mutually exclusive with --k_values)")
    parser.add_argument("--mc", type=int, default=50, help="Monte Carlo rounds (default: 50)")
    parser.add_argument("--greedy_mc", type=int, default=5)
    parser.add_argument("--ic_prob", type=float, default=0, help="IC probability, 0=adaptive")
    parser.add_argument("--lt_theta", type=float, default=0.14, help="HLT theta_max (default: 0.14)")
    parser.add_argument("--skip_greedy", action="store_true")
    parser.add_argument("--random_repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--real_name", type=str, default=None,
                        help="Real hypergraph filename for accuracy comparison")
    parser.add_argument("--models", type=str, nargs='+', default=None,
                        help="Diffusion models to run (e.g. LT IC WC)")
    parser.add_argument("--strategies", type=str, nargs='+', default=None,
                        help="Seed strategies to use (e.g. Degree PageRank)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    global MODELS_ORDER, MODELS
    if args.models:
        valid = [m.upper() for m in args.models if m.upper() in ALL_MODELS]
        if valid:
            MODELS_ORDER = [m for m in ALL_MODELS_ORDER if m in valid]
            MODELS = {k: v for k, v in ALL_MODELS.items() if k in valid}

    active_strategies = None
    if args.strategies:
        smap = {s.lower(): s for s in STRATEGIES}
        active_strategies = [smap[s.lower()] for s in args.strategies if s.lower() in smap]

    input_dir = os.path.abspath(args.input_dir)
    if not os.path.isdir(input_dir):
        print(f"[ERROR] {input_dir} not found"); sys.exit(1)
    txt_files = sorted(glob.glob(os.path.join(input_dir, "*.txt")))
    if not txt_files:
        print(f"[ERROR] No .txt in {input_dir}"); sys.exit(1)

    out_dir = os.path.abspath(args.output) if args.output else os.path.join(input_dir, "IM_results")
    os.makedirs(out_dir, exist_ok=True)

    real_key = args.real_name
    if not real_key:
        for f in txt_files:
            if 'real' in os.path.basename(f).lower():
                real_key = os.path.basename(f)
                break

    use_pct = args.k_pct is not None
    k_pct_values = args.k_pct if use_pct else None

    print(f"\n{'='*65}")
    print(f"  Hypergraph Influence Maximization")
    print(f"{'='*65}")
    print(f"  Input:  {input_dir}")
    print(f"  Output: {out_dir}")
    print(f"  Files:  {len(txt_files)}")
    print(f"  MC: {args.mc}  IC_prob: {'auto' if args.ic_prob==0 else args.ic_prob}  LT_theta: {args.lt_theta}")
    print(f"  Models: {MODELS_ORDER}")
    print(f"{'='*65}\n")

    all_results = {}
    total_t0 = time.time()

    for fi, fpath in enumerate(txt_files):
        fname = os.path.basename(fpath)
        print(f"[{fi+1}/{len(txt_files)}] {fname}")
        hg = Hypergraph.from_file(fpath)
        print(f"  {hg.summary()}")
        if hg.num_nodes == 0:
            print(f"  SKIP (empty)"); continue

        if use_pct:
            vk = list(dict.fromkeys(
                min(int(round(p / 100.0 * hg.num_nodes)), hg.num_nodes) for p in k_pct_values))
        else:
            vk = [k for k in args.k_values if k <= hg.num_nodes] or [min(hg.num_nodes, 5)]

        t0 = time.time()
        results, used_ic_prob = run_experiment(
            hg, vk, args.mc, args.ic_prob, args.skip_greedy,
            args.greedy_mc, args.random_repeat,
            strategies=active_strategies, lt_theta=args.lt_theta)
        print(f"  DONE in {time.time()-t0:.1f}s")

        plot_single(results, out_dir, fname, vk, hg.num_nodes)

        jr = {}
        for mk, md in results.items():
            jr[mk] = {}
            for sn, kv in md.items():
                if use_pct:
                    jr[mk][sn] = {str(p): kv.get(min(int(round(p/100*hg.num_nodes)), hg.num_nodes), 0)
                                  for p in k_pct_values}
                else:
                    jr[mk][sn] = {str(k): v for k, v in kv.items()}

        jd = {'filename': fname, 'num_nodes': hg.num_nodes, 'num_edges': hg.num_edges,
              'k_values': vk, 'ic_prob_used': used_ic_prob, 'lt_theta': args.lt_theta,
              'mc_rounds': args.mc, 'results': jr, 'timestamp': datetime.now().isoformat()}
        if use_pct:
            jd['k_pct'] = list(k_pct_values)
        jp = os.path.join(out_dir, f'{os.path.splitext(fname)[0]}_results.json')
        with open(jp, 'w', encoding='utf-8') as f:
            json.dump(jd, f, indent=2)

        all_results[fname] = {'results': results, 'num_nodes': hg.num_nodes, 'num_edges': hg.num_edges}
        print()

    if len(all_results) > 1:
        print("Generating summary plots...")
        plot_all_in_one(all_results, out_dir, args.k_values)
        plot_heatmap(all_results, out_dir, args.k_values)
        if real_key:
            plot_accuracy_vs_real(all_results, out_dir, real_key, args.k_values)

    print(f"\nALL DONE! {len(all_results)} files, {time.time()-total_t0:.0f}s total")
    print(f"Results: {out_dir}\n")


if __name__ == '__main__':
    main()
