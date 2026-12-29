# GraphGuard

### Structural Robustness Analysis of Graph Convolutional Networks

An empirical investigation of edge-dropout regularization and the robustness of Graph Convolutional Networks (GCNs) against random structural corruption in citation networks.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch-Geometric-blue)
![Dataset](https://img.shields.io/badge/Dataset-Cora-green)
![Research](https://img.shields.io/badge/Type-Empirical%20Research-lightgrey)

---

## 1. Research Overview

Graph Neural Networks rely on graph connectivity to aggregate information from neighboring nodes. However, real-world graphs may contain missing connections, noisy relationships, or incorrectly established edges.

GraphGuard investigates how structural corruption affects Graph Convolutional Networks and whether stochastic edge dropout during training improves their robustness.

The study distinguishes between absolute predictive performance and robustness measured relative to clean-graph performance.

### Central Research Question

**Does edge-dropout regularization improve the structural robustness of Graph Convolutional Networks under random edge addition and removal?**

### Research Objectives

- Establish a baseline GCN for node classification.
- Quantify sensitivity to random edge addition and removal.
- Investigate edge dropout as a structural regularization technique.
- Perform dropout probability ablation.
- Evaluate performance across multiple training seeds and corruption realizations.
- Distinguish predictive performance improvements from genuine robustness gains.
- Quantify uncertainty using paired statistical confidence intervals.

---

## 2. Experimental Scope

| Component | Configuration |
|---|---|
| Dataset | Cora citation network |
| Learning setting | Transductive node classification |
| Model architecture | Two-layer GCN |
| Trained models | 25 |
| Training seeds | 5 |
| Edge-dropout configurations | 5 |
| Corruption types | Random edge addition and removal |
| Corruption rates | 5%, 10%, 20%, 30% |
| Corruption graph samples | 80 |
| Validation evaluation records | 1,025 |
| Final test evaluation records | 410 |
| Total evaluation records | 1,435 |
| Evaluation metrics | Accuracy and Macro F1 |

Evaluation records represent repeated measurements across trained models and graph realizations, rather than independent training experiments.

---

## 3. Dataset

The study uses the Cora citation network through the PyTorch Geometric Planetoid dataset interface.

| Dataset property | Value |
|---|---:|
| Nodes | 2,708 |
| Node features | 1,433 |
| Unique undirected edges | 5,278 |
| Bidirectional edge entries | 10,556 |
| Classes | 7 |
| Training nodes | 140 |
| Validation nodes | 500 |
| Test nodes | 1,000 |

Node features represent document attributes, while graph edges represent citation relationships. The task is to classify documents into their respective research categories.

---

## 4. Model Architecture

The baseline and edge-dropout models share the same two-layer GCN architecture.

```text
Input Node Features (1433)
            |
        GCNConv
            |
    Hidden Features (16)
            |
           ReLU
            |
    Feature Dropout (0.5)
            |
        GCNConv
            |
     Output Logits (7)
```

The GCN propagation rule follows the normalized neighborhood aggregation formulation introduced by Kipf and Welling.

$$
H^{(l+1)} = \sigma\left(\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}H^{(l)}W^{(l)}\right)
$$

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Hidden channels | 16 |
| Activation | ReLU |
| Feature dropout | 0.5 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Weight decay | 0.0005 |
| Training epochs | 200 |
| Loss function | Cross-entropy |
| Random seeds | 42, 123, 2024, 7, 99 |
| Checkpoint selection | Highest clean validation accuracy |

Edge dropout changes the graph connectivity supplied to the GCN during training. It does not introduce a different neural network architecture.

---

## 5. Experimental Methodology

### 5.1 Baseline GCN

A standard GCN is trained on the original graph without edge dropout.

### 5.2 Structural Corruption

Two random structural corruption mechanisms are investigated:

- **Edge addition:** Randomly introduce connections between previously unconnected nodes.
- **Edge removal:** Randomly remove existing graph connections.

Corruption rates are calculated relative to the original number of unique undirected edges.

The graph is maintained as an undirected network represented using bidirectional edge entries.

### 5.3 Edge-Dropout Regularization

During training, existing edges are randomly removed with probability p.

Five dropout probabilities are investigated:

$$
p \in \{0.0, 0.1, 0.2, 0.3, 0.4\}
$$

Edge dropout is disabled during evaluation.

### 5.4 Multi-Seed Evaluation

Each dropout configuration is trained using five random seeds, producing 25 trained models.

Each noisy condition is evaluated using five graph realizations. The same corruption samples are shared across model configurations to support paired comparisons.

### 5.5 Validation-Based Model Selection

The dropout probability is selected using the highest mean accuracy across corrupted validation conditions.

The selected probability is subsequently compared against the baseline using a separately generated test corruption bank.

### 5.6 Statistical Analysis

Corruption realizations are averaged within each training seed before statistical comparisons.

Paired differences and 95% Student's t-confidence intervals are calculated across the five training seeds.

These intervals are exploratory, unadjusted for multiple comparisons, and conditional on the generated corruption samples.

---

## 6. Dropout Probability Ablation

![Dropout Probability Ablation](figures/figure_01_dropout_ablation.png)

Mean performance across corrupted validation conditions:

| Edge dropout | Accuracy (%) | Macro F1 (%) |
|---:|---:|---:|
| 0.0 | 76.44 | 75.20 |
| 0.1 | 76.20 | 75.01 |
| 0.2 | 76.71 | 75.42 |
| **0.3** | **76.82** | 75.31 |
| 0.4 | 76.73 | 75.42 |

The dropout probability of 0.3 achieves the highest mean corrupted validation accuracy and is selected for the final test comparison.

The observed differences are modest and do not establish statistical superiority.

### Sensitivity to Structural Corruption

![Ablation Robustness Curves](figures/figure_02_ablation_robustness_curves.png)

Random edge addition generally causes greater performance degradation than random edge removal.

The selected dropout configuration performs particularly well under edge addition, but does not consistently dominate every edge-removal condition.

---

## 7. Final Test Results

![Final Test Performance](figures/figure_03_final_test_performance.png)

The baseline GCN is compared against the validation-selected edge-dropout GCN with p = 0.3.

### Test Accuracy

| Corruption | Noise | Baseline (%) | Edge Dropout (%) |
|---|---:|---:|---:|
| Clean | 0% | 79.80 | 80.58 |
| Addition | 5% | 79.26 | 80.00 |
| Addition | 10% | 78.45 | 79.13 |
| Addition | 20% | 77.10 | 78.00 |
| Addition | 30% | 76.59 | 77.62 |
| Removal | 5% | 79.39 | 80.22 |
| Removal | 10% | 78.97 | 79.77 |
| Removal | 20% | 78.28 | 78.85 |
| Removal | 30% | 77.59 | 77.92 |

The edge-dropout configuration achieves higher mean accuracy and Macro F1 across all nine evaluated test conditions.

The largest mean absolute accuracy improvement is approximately 1.03 percentage points under 30% edge addition.

However, higher absolute performance does not necessarily indicate improved structural robustness.

---

## 8. Clean-Relative Robustness Analysis

Structural robustness is evaluated using the performance degradation relative to each model's clean-graph performance.

$$
D = M_{\text{clean}} - M_{\text{corrupted}}
$$

The robustness gain from edge dropout is defined as:

$$
G = D_{\text{baseline}} - D_{\text{edge dropout}}
$$

A positive robustness gain indicates reduced degradation.

![Clean Relative Degradation](figures/figure_04_clean_relative_degradation.png)

### Performance Degradation at 30% Corruption

| Condition | Baseline degradation (pp) | Edge-dropout degradation (pp) |
|---|---:|---:|
| Edge addition — Accuracy | 3.21 | 2.96 |
| Edge removal — Accuracy | 2.21 | 2.66 |
| Edge addition — Macro F1 | 3.39 | 3.03 |
| Edge removal — Macro F1 | 2.30 | 2.58 |

Edge dropout exhibits mixed clean-relative robustness effects.

While it reduces mean degradation under severe edge addition, it increases mean degradation under severe edge removal.

This distinction highlights why clean-relative degradation should be considered alongside absolute predictive performance.

---

## 9. Statistical Confidence Intervals

![Statistical Confidence Intervals](figures/figure_05_statistical_confidence_intervals.png)

The final statistical analysis includes:

- 18 paired absolute performance comparisons.
- 16 paired clean-relative robustness comparisons.
- 34 exploratory 95% confidence intervals.

All 34 confidence intervals include zero.

Consequently, the observed improvements are insufficient to establish statistically significant performance or robustness gains under the evaluated experimental conditions.

This does not demonstrate that edge dropout has no effect; it indicates that the available evidence is inconclusive.

---

## 10. Key Research Findings

1. Random structural corruption reduces GCN predictive performance.
2. Random edge addition is generally more damaging than random edge removal.
3. A dropout probability of 0.3 achieves the highest mean corrupted validation accuracy among the evaluated configurations.
4. The selected edge-dropout model achieves consistently higher mean absolute test performance.
5. Clean-relative robustness improvements are mixed and depend on corruption type and intensity.
6. Paired statistical analysis does not establish significant improvements.
7. Absolute predictive performance and structural robustness should be evaluated separately.

---

## 11. Repository Structure

```text
GraphGuard/
├── figures/
│   ├── figure_01_dropout_ablation.png
│   ├── figure_02_ablation_robustness_curves.png
│   ├── figure_03_final_test_performance.png
│   ├── figure_04_clean_relative_degradation.png
│   ├── figure_05_statistical_confidence_intervals.png
│   └── Corresponding PDF figures
├── results/
│   └── 14 experimental CSV files
├── models/
│   ├── 25 trained model checkpoints
│   └── checkpoint_manifest.csv
├── notebooks/
│   └── GraphGuard_Experiments.ipynb
├── graphs/
│   └── README.md
├── experiment_config.json
├── requirements.txt
└── README.md
```

---

## 12. Installation and Reproduction

### Clone the repository

```bash
git clone https://github.com/Prasann3322/GraphGuard.git
cd GraphGuard
```

### Install dependencies

```bash
pip install -r requirements.txt
```

Platform-specific PyTorch installation requirements may apply.

### Run the experiments

Open the experimental notebook:

[GraphGuard_Experiments.ipynb](notebooks/GraphGuard_Experiments.ipynb)

The notebook contains the experimental implementation, training procedure, graph corruption methodology, evaluation pipeline, statistical analysis, and visualization code.

Google Colab-specific export cells may require adaptation when running locally.

### Reproducibility Resources

The repository includes:

- Recorded experimental hyperparameters.
- Training seeds and software versions.
- Raw evaluation records.
- Aggregated statistical results.
- Trained model checkpoints.
- Research visualizations.

Exact graph tensors are preserved in a private research archive and excluded from public distribution pending verification of dataset redistribution permissions.

Regenerated graph samples and retraining results may differ across software environments.

Independent end-to-end reproduction has not yet been verified.

---

## 13. Limitations

- Evaluation is restricted to the Cora benchmark.
- Only five training seeds are considered.
- Structural corruption is random rather than adversarial.
- Statistical intervals are conditional on fixed corruption samples.
- Confidence intervals are exploratory and unadjusted for multiple comparisons.
- The test set was inspected during preliminary experiments.
- The study evaluates an existing regularization technique rather than introducing a novel GNN architecture.

---

## 14. Future Research Directions

- Cross-dataset validation on CiteSeer and PubMed.
- Evaluation against adversarial structural perturbations.
- Structure-aware edge-dropout strategies.
- Joint node-feature and graph-structure corruption.
- Larger multi-seed statistical studies.
- Comparison with alternative graph neural network architectures.

These directions are proposed extensions and are not part of the completed experimental study.

---

## 15. Conclusion

GraphGuard provides an empirical investigation of the relationship between structural corruption, edge-dropout regularization, and GCN predictive performance.

Although edge dropout produces modest descriptive improvements in absolute test performance, its clean-relative robustness benefits are inconsistent.

The findings motivate more comprehensive evaluation and structure-aware regularization approaches, while emphasizing the importance of statistical uncertainty in graph machine learning research.

---

## 16. References

1. Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR. https://arxiv.org/abs/1609.02907

2. Rong, Y., Huang, W., Xu, T., & Huang, J. (2020). DropEdge: Towards Deep Graph Convolutional Networks on Node Classification. ICLR. https://arxiv.org/abs/1907.10903

3. Yang, Z., Cohen, W. W., & Salakhutdinov, R. (2016). Revisiting Semi-Supervised Learning with Graph Embeddings. ICML. https://arxiv.org/abs/1603.08861

4. Fey, M., & Lenssen, J. E. (2019). Fast Graph Representation Learning with PyTorch Geometric. https://arxiv.org/abs/1903.02428

---

## Author

**Prasann Soni**

B.Tech — Information Technology

Bundelkhand Institute of Engineering and Technology, Jhansi

GitHub: [Prasann3322](https://github.com/Prasann3322)

---

*GraphGuard is an independent empirical research project. It is not a peer-reviewed publication.*

## Research Report

[Read the full research report (PDF)](docs/GraphGuard_Final_Research_Report.pdf)