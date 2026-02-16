"""Accuracy visualization based on activation rates for influence maximization results."""

import os, sys, json, argparse, glob, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

MODELS_ORDER = ['LT', 'IC', 'WC']
MODEL_NAMES = {
    'LT': 'Hypergraph LT (HLT)',
    'IC': 'Hypergraph IC (HIC)',
    'WC': 'Weighted Cascade (WC)',
}
STRATS = ['Degree', 'PageRank', 'Random', 'Betweenness', 'Closeness']
STRAT_COLORS = {
    'Degree': '#4CAF50', 'PageRank': '#FF9800', 'Random': '#2196F3',
    'Betweenness': '#9C27B0', 'Closeness': '#00BCD4',
}
STRAT_LS = {'Degree': '-', 'PageRank': '--', 'Random': '-.', 'Betweenness': ':', 'Closeness': (0,(3,1,1,1))}
STRAT_MK = {'Degree': 's', 'PageRank': '^', 'Random': 'o', 'Betweenness': 'v', 'Closeness': 'D'}
DS_COLORS = ['#E53935', '#1E88E5', '#43A047', '#FB8C00', '#8E24AA',
             '#00ACC1', '#6D4C41', '#D81B60', '#3949AB', '#00897B', '#546E7A']


def load_all(result_dir, real_json=None):
    files = sorted(glob.glob(os.path.join(result_dir, "*_results.json")))
    all_data, real_key = {}, None
    for fp in files:
        with open(fp, 'r', encoding='utf-8') as f:
            d = json.load(f)
        fn = d['filename']
        all_data[fn] = d
        bn = os.path.basename(fp).lower()
        if real_json and os.path.basename(fp) == real_json:
            real_key = fn
        elif not real_json and 'real' in bn:
            real_key = fn
    return all_data, real_key


def to_rate(spread, num_nodes):
    return spread / max(num_nodes, 1) * 100.0


def acc(real_rate, synth_rate):
    if real_rate <= 0:
        return 0.0
    return max(0.0, min(100.0, (1 - abs(real_rate - synth_rate) / real_rate) * 100))


def plot_spread_comparison(all_data, out_dir):
    fnames = list(all_data.keys())
    if len(fnames) < 2:
        return
    use_pct = any('k_pct' in all_data[fn] for fn in fnames)
    models_present = set()
    strats_present = set()
    for fn in fnames:
        for mk in all_data[fn]['results']:
            models_present.add(mk)
            for sn in all_data[fn]['results'][mk]:
                strats_present.add(sn)
    for mk in [m for m in MODELS_ORDER if m in models_present]:
        for sn in [s for s in STRATS if s in strats_present]:
            fig, ax = plt.subplots(figsize=(12, 7))
            for di, fn in enumerate(fnames):
                if mk not in all_data[fn]['results'] or sn not in all_data[fn]['results'][mk]:
                    continue
                md = all_data[fn]['results'][mk]
                nn = all_data[fn]['num_nodes']
                is_real = 'real' in fn.lower()
                short = os.path.splitext(fn)[0][:22]
                raw_keys = sorted(md[sn].keys(), key=lambda x: float(x))
                x_vals = [float(k) for k in raw_keys]
                rates = [to_rate(md[sn][k], nn) for k in raw_keys]
                ax.plot(x_vals, rates, color=DS_COLORS[di % len(DS_COLORS)],
                        linestyle='-' if is_real else '--',
                        marker='*' if is_real else STRAT_MK.get(sn, 's'),
                        ms=9 if is_real else 5, lw=3.0 if is_real else 1.5,
                        label=f'{"[REAL] " if is_real else ""}{short}',
                        alpha=1.0 if is_real else 0.75, zorder=10 if is_real else 1)
            ax.set_xlabel('Seed Set Size (% of nodes)' if use_pct else 'Seed Set Size (k)', fontsize=13)
            ax.set_ylabel('Activation Rate (%)', fontsize=13)
            ax.set_title(f'{MODEL_NAMES.get(mk, mk)} - Strategy: {sn}', fontsize=14, fontweight='bold')
            ax.legend(fontsize=8, loc='upper left')
            ax.grid(True, alpha=0.3); ax.set_xlim(left=0); ax.set_ylim(bottom=0)
            plt.tight_layout()
            p = os.path.join(out_dir, f'all_comparison_{mk}_{sn}.png')
            fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
            print(f"  [saved] {p}")


def plot_accuracy_line(all_data, real_key, out_dir):
    if real_key not in all_data:
        return
    real_d = all_data[real_key]
    real_res, real_nn = real_d['results'], real_d['num_nodes']
    synth_names = [fn for fn in all_data if fn != real_key]
    for mk in MODELS_ORDER:
        if mk not in real_res:
            continue
        fig, ax = plt.subplots(figsize=(12, 7))
        for di, fn in enumerate(synth_names):
            if mk not in all_data[fn]['results']:
                continue
            syn_res, syn_nn = all_data[fn]['results'][mk], all_data[fn]['num_nodes']
            short = os.path.splitext(fn)[0][:22]
            for sn in STRATS:
                if sn not in real_res[mk] or sn not in syn_res:
                    continue
                raw_keys = sorted(real_res[mk][sn].keys(), key=lambda x: float(x))
                accs, vks = [], []
                for sk in raw_keys:
                    if sk in syn_res[sn]:
                        rr = to_rate(real_res[mk][sn][sk], real_nn)
                        sr = to_rate(syn_res[sn][sk], syn_nn)
                        accs.append(acc(rr, sr)); vks.append(float(sk))
                if vks:
                    ax.plot(vks, accs, color=DS_COLORS[di % len(DS_COLORS)],
                            linestyle=STRAT_LS.get(sn, '-'), marker=STRAT_MK.get(sn, 'o'),
                            ms=5, lw=1.8, alpha=0.85, label=f'{short} ({sn})')
        ax.set_xlabel('Seed Set Size (k)', fontsize=13)
        ax.set_ylabel('Accuracy (%)', fontsize=13)
        ax.set_title(f'{MODEL_NAMES[mk]} - Accuracy vs Real', fontsize=14, fontweight='bold')
        ax.set_ylim(-5, 110)
        ax.axhline(y=100, color='red', linestyle=':', alpha=0.4, lw=1.5)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc='lower right', ncol=2)
        plt.tight_layout()
        p = os.path.join(out_dir, f'accuracy_{mk}.png')
        fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
        print(f"  [saved] {p}")


def plot_accuracy_bar(all_data, real_key, out_dir):
    if real_key not in all_data:
        return
    real_d = all_data[real_key]
    real_res, real_nn = real_d['results'], real_d['num_nodes']
    synth_names = [fn for fn in all_data if fn != real_key]
    for mk in MODELS_ORDER:
        if mk not in real_res:
            continue
        fig, ax = plt.subplots(figsize=(max(10, len(synth_names)*1.2), 6))
        x = np.arange(len(synth_names))
        active_strats = [sn for sn in STRATS if sn in real_res.get(mk, {})]
        n_strats = max(len(active_strats), 1)
        width = 0.8 / n_strats
        for si, sn in enumerate(active_strats):
            offset = (si - (n_strats - 1) / 2) * width
            avg_accs = []
            for fn in synth_names:
                if mk not in all_data[fn]['results'] or sn not in all_data[fn]['results'][mk]:
                    avg_accs.append(0); continue
                syn_nn = all_data[fn]['num_nodes']
                accs = [acc(to_rate(rv, real_nn), to_rate(all_data[fn]['results'][mk][sn].get(sk, 0), syn_nn))
                        for sk, rv in real_res[mk][sn].items() if sk in all_data[fn]['results'][mk][sn]]
                avg_accs.append(np.mean(accs) if accs else 0)
            bars = ax.bar(x + offset, avg_accs, width, color=STRAT_COLORS[sn], alpha=0.85, label=sn)
            for r, v in zip(bars, avg_accs):
                ax.text(r.get_x() + r.get_width()/2, r.get_height()+1, f'{v:.0f}%',
                       ha='center', va='bottom', fontsize=7, fontweight='bold')
        short_names = [os.path.splitext(fn)[0][:16] for fn in synth_names]
        ax.set_xticks(x); ax.set_xticklabels(short_names, fontsize=8, rotation=30, ha='right')
        ax.set_ylabel('Avg Accuracy (%)', fontsize=12)
        ax.set_title(f'{MODEL_NAMES[mk]} - Accuracy vs Real', fontsize=13, fontweight='bold')
        ax.set_ylim(0, 120); ax.axhline(y=100, color='red', linestyle=':', alpha=0.3)
        ax.legend(fontsize=10); ax.grid(True, alpha=0.2, axis='y')
        plt.tight_layout()
        p = os.path.join(out_dir, f'accuracy_bar_{mk}.png')
        fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
        print(f"  [saved] {p}")


def plot_heatmap(all_data, out_dir, k_vals):
    fnames = list(all_data.keys())
    if len(fnames) < 2:
        return
    mid_k = str(k_vals[len(k_vals)//2]) if k_vals else '10'
    for mk in MODELS_ORDER:
        strats = next((list(all_data[fn]['results'][mk].keys()) for fn in fnames if mk in all_data[fn]['results']), [])
        if not strats:
            continue
        data, ylabels = [], []
        for fn in fnames:
            nn = all_data[fn]['num_nodes']
            ylabels.append(f'{os.path.splitext(fn)[0][:25]} (n={nn})')
            data.append([to_rate(all_data[fn]['results'].get(mk, {}).get(s, {}).get(mid_k, 0), nn) for s in strats])
        data = np.array(data)
        fig, ax = plt.subplots(figsize=(max(6, len(strats)*1.8), max(4, len(fnames)*0.7)))
        im = ax.imshow(data, cmap='YlOrRd', aspect='auto')
        ax.set_xticks(range(len(strats))); ax.set_xticklabels(strats, fontsize=10)
        ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels, fontsize=8)
        for i in range(len(ylabels)):
            for j in range(len(strats)):
                ax.text(j, i, f'{data[i,j]:.1f}%', ha='center', va='center', fontsize=7,
                       color='white' if data[i,j] > data.max()*0.6 else 'black')
        ax.set_title(f'{MODEL_NAMES[mk]} - Activation Rate at k={mid_k}', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Activation Rate (%)')
        plt.tight_layout()
        p = os.path.join(out_dir, f'heatmap_{mk}_k{mid_k}.png')
        fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
        print(f"  [saved] {p}")


def export_csv(all_data, out_dir):
    fnames = list(all_data.keys())
    if not fnames:
        return
    models_present = set()
    strats_present = set()
    for fn in fnames:
        for mk in all_data[fn]['results']:
            models_present.add(mk)
            for sn in all_data[fn]['results'][mk]:
                strats_present.add(sn)
    for mk in [m for m in MODELS_ORDER if m in models_present]:
        for sn in strats_present:
            all_keys = set()
            for fn in fnames:
                all_keys.update(all_data[fn].get('results', {}).get(mk, {}).get(sn, {}).keys())
            if not all_keys:
                continue
            sorted_keys = sorted(all_keys, key=lambda x: float(x))
            header = ['Dataset'] + [f'k={k}' for k in sorted_keys]
            rows = []
            for fn in fnames:
                res = all_data[fn].get('results', {}).get(mk, {}).get(sn, {})
                rows.append([os.path.splitext(fn)[0]] + [res.get(k, '') for k in sorted_keys])
            csv_name = f'results_{MODEL_NAMES.get(mk, mk)}_{sn}.csv'.replace(' ', '_').replace('(', '').replace(')', '')
            csv_path = os.path.join(out_dir, csv_name)
            with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow(header)
                csv.writer(f).writerows(rows)
            print(f"  [csv] {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Accuracy visualization based on activation rates")
    parser.add_argument("result_dir", help="IM results directory")
    parser.add_argument("--real", default=None, help="Real hypergraph JSON filename")
    parser.add_argument("--exclude", nargs='*', default=[], help="Keywords to exclude")
    args = parser.parse_args()

    result_dir = os.path.abspath(args.result_dir)
    if not os.path.isdir(result_dir):
        print(f"[ERROR] {result_dir} not found"); sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Accuracy Visualization")
    print(f"{'='*60}")

    all_data, real_key = load_all(result_dir, args.real)
    if args.exclude:
        for fn in list(all_data.keys()):
            if fn != real_key and any(kw.lower() in fn.lower() for kw in args.exclude):
                del all_data[fn]

    for fn in all_data:
        tag = " [REAL]" if fn == real_key else ""
        print(f"  {os.path.splitext(fn)[0]:30s} |V|={all_data[fn]['num_nodes']}{tag}")

    if not real_key:
        print("[ERROR] No real hypergraph found. Use --real"); sys.exit(1)

    k_vals = all_data[real_key].get('k_values', [10])

    print("\n  1/5 Spread comparison...")
    plot_spread_comparison(all_data, result_dir)
    print("  2/5 Accuracy line plots...")
    plot_accuracy_line(all_data, real_key, result_dir)
    print("  3/5 Accuracy bar charts...")
    plot_accuracy_bar(all_data, real_key, result_dir)
    print("  4/5 Heatmaps...")
    plot_heatmap(all_data, result_dir, k_vals)
    print("  5/5 CSV export...")
    export_csv(all_data, result_dir)

    print(f"\n  Done! Results in: {result_dir}\n")


if __name__ == '__main__':
    main()
