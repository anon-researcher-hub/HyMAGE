# HyMAGE: Hypergraph Multi-Agent Generation Engine

HyMAGE is an LLM-driven framework for generating realistic synthetic hypergraphs using **Semantic Preferential Attachment (SPA)**. Nodes autonomously propose, join, and dissolve hyperedges through LLM-based semantic decision-making combined with preferential attachment dynamics.

![Main Mechanism](Fig/Main.png)

## Key Features

- **Semantic Preferential Attachment**: Nodes form and dissolve hyperedges via LLM-based semantic reasoning, producing structurally and semantically realistic hypergraphs.
- **Continuous Evolution Control**: Sigmoid-based dynamic balancing of edge addition and dissolution across iterations.
- **Multi-Agent Architecture**: Separate agents handle edge generation and dissolution with node-autonomous decision-making.
- **Flexible Entity Support**: Generate personas (US demographics), drug products, biological reactants, e-commerce entities, or custom types.
- **Comprehensive Benchmarks**: Built-in evaluation through influence maximization (IM) and hypergraph neural network (HGNN) classification.

## Project Structure

```
HyMAGE/
├── HyMAGE-Main/            # Core hypergraph generator
│   ├── run.py               # Main entry point
│   ├── agents.py            # Edge generation & dissolution agents
│   ├── evolution.py         # Evolution controller & entity adapter
│   └── utils.py             # LLM client & utilities
├── HyMAGE-EntityGen/        # Entity (node) generation
│   ├── entity_generator.py              # LLM-based entity generation
│   ├── generate_personas_standalone.py  # US demographic persona generator
│   └── augment_personas_algebra.py      # Academic attribute augmentation
├── HyMAGE_IM/               # Influence maximization benchmarks
│   ├── hypergraph_im.py     # Diffusion models & seed strategies
│   └── plot_accuracy.py     # Accuracy visualization
├── HyMAGE-HGNN/             # Hypergraph neural network evaluation
│   └── hgnn_node_classification.py  # HGNN node classification
├── Fig/                     # Figures
├── requirements.txt         # Python dependencies
└── README.md
```

## Installation

```bash
git clone https://github.com/anonymous/HyMAGE.git
cd HyMAGE
pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical computation |
| `pandas` | Demographic data processing |
| `openai` | LLM API client |
| `matplotlib` | Visualization |
| `torch` | HGNN model |
| `scikit-learn` | Feature encoding & evaluation |
| `tabulate` | Result table formatting |
| `sentence-transformers` | Sentence-BERT embeddings (optional) |

## Quick Start

### 1. Generate Entities

Generate synthetic personas based on US demographic distributions:

```bash
cd HyMAGE-EntityGen
python generate_personas_standalone.py --n 1000 --output personas_1000.json
```

Or generate other entity types via LLM:

```bash
python entity_generator.py --entity_type drug --n 200 --model gpt-3.5-turbo \
    --api_key_file api-key.txt --output drugs_200.json
```

Optionally augment personas with academic attributes:

```bash
python augment_personas_algebra.py --input personas_1000.json \
    --output personas_1000_augmented.json --model gpt-3.5-turbo
```

### 2. Generate Hypergraph

Run the core SPA hypergraph generator:

```bash
cd HyMAGE-Main
python run.py --entities ../HyMAGE-EntityGen/personas_1000.json \
    --config path/to/reference_hypergraph.txt \
    --output ./output \
    --model gpt-3.5-turbo \
    --pa_prob 0.7 \
    --max_iterations 100
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `--entities` | Path to entity JSON file | (required) |
| `--config` | Reference hypergraph file (edge size distribution) | (required) |
| `--output` | Output directory | `./output` |
| `--model` | LLM model (`gpt-3.5-turbo`, `gpt-4o`, `qwen2.5-7b`, etc.) | `gpt-3.5-turbo` |
| `--pa_prob` | Preferential attachment probability (0–1) | `0.7` |
| `--max_iterations` | Maximum evolution iterations | `100` |
| `--semantic` | Semantic preset or custom description | `None` |
| `--base_url` | OpenAI-compatible API base URL | `https://api.openai.com/v1` |

### 3. Evaluate with Influence Maximization

```bash
cd HyMAGE_IM
python hypergraph_im.py --real_dir path/to/real_hypergraph/ \
    --synth_dir path/to/synthetic_hypergraph/ \
    --output_dir ./im_results
```

### 4. Evaluate with HGNN Classification

```bash
cd HyMAGE-HGNN
python hgnn_node_classification.py
```

## Benchmark Platform

The benchmark evaluation system compares synthetic hypergraphs against real-world hypergraphs through two complementary lenses.  
For more details and code, see the [HyMAGE Benchmark repository](https://github.com/anon-researcher-hub/HyMAGE-Benchmark).

![Benchmark Structure](Fig/Benchmarks.png)

### Visualization

![Benchmark Visualization](Fig/Benchmark_Viz.png)

## API Key Setup

Create an `api-key.txt` file in the working directory containing your OpenAI API key:

```
sk-your-api-key-here
```

The framework supports OpenAI-compatible APIs. Use `--base_url` to specify alternative endpoints (e.g., for Qwen models via local or third-party providers).

## Supported LLM Models

- **OpenAI**: `gpt-3.5-turbo`, `gpt-4-turbo`, `gpt-4o`
- **Qwen**: `qwen2.5-3b`, `qwen2.5-7b` (via compatible API endpoints)

## License

This project is released under the MIT License.

