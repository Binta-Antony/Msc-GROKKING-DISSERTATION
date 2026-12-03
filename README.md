# Delayed Generalization (Grokking) in Neural Networks

**MSc dissertation research | MNIST and CIFAR-10 | PyTorch / Google Colab**

This repository documents an experimental investigation of **delayed generalization** in multilayer perceptrons (MLPs). It examines how **initialization scale** affects the time between fitting the training set and reaching a sustained test-accuracy threshold on MNIST, and how prolonged optimization behaves in selected CIFAR-10 experiments.


## Research questions

1. **MNIST:** How does initialization scale influence the timing, occurrence, and reproducibility of delayed generalization in MLPs?
2. **MNIST vs. CIFAR-10:** How do generalization performance and training stability differ between the investigated configurations during prolonged optimization?

## Experiment overview

| Feature | MNIST | CIFAR-10 (50,000-step investigation) |
|---|---|---|
| Training examples | 1,000 from the official training split | 1,000 from the official training split |
| Evaluation examples | 10,000 official **test** images | 1,000 disjoint **validation** images sampled from the official training split |
| Model | MLP: 784 → 200 → 200 → 10, ReLU | MLP: 3072 → 200 → 200 → 10, ReLU |
| Initialization scale | 2, 4, 8 | 8 |
| Seeds | 5 per scale (15 runs) | 3 runs |
| Training steps | 100,000 per run | 50,000 per run |
| Optimizer | AdamW | AdamW |
| Learning rate / weight decay | 0.001 / 0.01 | 0.001 / 0.01 |
| Loss / batch size | One-hot MSE / 200 | One-hot MSE / 200 |
| Precision | float64 | float32 |

**Important methodological distinction:** In the recorded MNIST implementation, initialization scales **weights and biases**; in the CIFAR-10 implementation, it scales the **linear weights only**. MNIST was repeatedly evaluated on the official test set, whereas CIFAR-10 used a held-out validation subset. These protocols are **not identical**, so differences cannot be attributed to the datasets alone.

## Main results

### MNIST: 15 runs

A run's **memorization step** is the first logged training accuracy ≥99%. Its **sustained-generalization step** is the first of five consecutive logged observations with test accuracy ≥80%. The **generalization delay** is the latter step minus the former.

| Initialization scale | Positive-delay runs | Mean delay (steps) | Mean final test accuracy (± sample SD) |
|---|---:|---:|---:|
| 2 | 0/5 | −49.8 | 88.28% ± 1.59 percentage points |
| 4 | 5/5 | 8,137.4 | 90.03% ± 0.27 percentage points |
| 8 | 5/5 | 33,483.4 | 88.99% ± 0.72 percentage points |

Increasing initialization scale was associated with a much longer generalization delay in these MNIST configurations. The observed test-accuracy improvements were largely **gradual**, so the threshold results should not be presented as definitive proof of a sudden grokking transition.

### CIFAR-10: three 50,000-step runs at scale 8

| Metric | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| First detected major training-accuracy collapse | Step 35,000 | Step 32,000 | Step 24,500 |
| Peak recorded validation accuracy | 21.6% | 21.4% | 23.2% |
| Final training accuracy | 12.0% | 19.1% | 75.5% |
| Final validation accuracy | 10.3% | 16.3% | 14.9% |

A **major collapse** is defined here as a recorded training accuracy ≥90% followed at the next logged observation by a fall of at least 40 percentage points. All three runs showed major collapses and weak validation performance. **Reliable delayed generalization was not demonstrated** in these CIFAR-10 configurations.

Checkpoint diagnostics further showed unusually near-uniform raw outputs and strong predicted-class concentration in **Seed 1** at the final checkpoint. This particular output pattern was **not equally present in Seeds 2 and 3**, and the underlying cause of the training collapses has not been established.

## Notebooks and repository contents

The main code records are:

| Notebook | Contents |
|---|---|
| `MNIST_1_Initialization_scales_2_4_and_8_per_5_seeds_.ipynb` *(or the GitHub-ready MNIST filename if renamed)* | MNIST reference training implementation and analysis of 15 saved MNIST runs |
| `CIFAR10_Grokking_Experiments_GitHub_Ready.ipynb` | Historical CIFAR-10 experiments at scales 2, 4 and 8, including pilots, continuations and analysis through 15,000 steps |
| `CIFAR10_Init8_Seed3_50000_GitHub_Ready.ipynb` | Fresh Seed 3 training to 50,000 steps; comparison of Seeds 1–3 from saved CSV histories; checkpoint-based output diagnostics |
| `figures/` | Uploaded accuracy, loss and generalization-analysis figures |

**Results files:** MNIST per-run CSVs follow `mnist_init{scale}_seed{seed}.csv` (15 files). Final CIFAR-10 histories follow `cifar10_init8_seed{seed}_step50000.csv` (three files). Their exact GitHub locations should be checked against the uploaded repository; notebook analysis cells still reference the original Google Drive locations.

**Code coverage limitation:** The MNIST notebook directly contains reference training code for **scale 8, seed 5**, while its analysis reads all 15 MNIST CSVs. The Seed 3 CIFAR-10 notebook **reads** the saved Seed 1 and Seed 2 histories for comparison; it does **not** contain the complete 50,000-step continuation code for Seeds 1 and 2. Thus, the available notebooks and results support inspection and analysis, but the repository is **not yet a fully self-contained reproduction pipeline for every run**.

## How to inspect the project

1. Open the notebooks directly in GitHub to view the code, markdown notes and preserved outputs; alternatively, open a copy in Google Colab.
2. Review the saved results tables and figures **before** executing any cells.
3. For an independent re-analysis, place the corresponding CSV files in a suitable directory and **adjust the Google Drive paths in a separate notebook copy**.
4. Install or provide the dependencies used in the code: Python, PyTorch, torchvision, NumPy, pandas, matplotlib and Hugging Face `datasets`; Google Colab/Google Drive are used in the original implementation.
5. **Do not select “Run all” on the original project Drive.** Some training cells depend on earlier interactive state or checkpoints, and completed-run files have overwrite-protection checks.

The CIFAR-10 Seed 1 and Seed 2 runs were continued from earlier checkpoints. The original continuation did not preserve all necessary random-number-generator / sampler state for a claim of exact, uninterrupted replay. The code and preserved notebook outputs were organized for GitHub presentation **without rerunning the experiments**.

## Research scope and limitations

- Findings concern the **specified MLPs, small training subsets and hyperparameters**; they do not establish universal behavior across architectures or datasets.
- The MNIST **official test split was monitored repeatedly** and is not an untouched final evaluation set.
- The CIFAR-10 validation set is drawn from the official training partition, **not** its official test split.
- A positive threshold-based delay does not, by itself, establish abrupt classical grokking.
- Training collapses are observed outcomes; their causal mechanism is **not proven** by these runs.
- Some historical notebooks depend on checkpoint files and original Drive folder layouts; large `.pt` files and downloaded datasets are not included here.


