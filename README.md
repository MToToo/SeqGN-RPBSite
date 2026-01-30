# SeqGN-RPBSite: Protein-RNA Binding Site Prediction

## Introduction

SeqGN-RPBSite is an effective framework for predicting RNA-binding residues by integrating multi-source sequence features with structural graph modeling.In this method, contextual residue representations are first extracted from the pretrained protein language model ESM-2 together with evolutionary profiles derived from PSSM and HMM. Protein structures are then modeled as residue-level graphs, where a k-nearest neighbor feature enhancement strategy and multi-step graph attention mechanism are employed to capture both local structural patterns and long-range contextual dependencies. Finally, a residue-level classifier is applied to identify RNA-binding sites. Extensive experiments on BioLiP-derived benchmark datasets demonstrate that SeqGN-RPBSite consistently outperforms existing state-of-the-art methods.

![image](images/Graphical_Abstract.png)

## System Requirements

### Operating System

- SeqGN-RPBSite was developed on a Linux environment with CUDA 12.8.

- Hardware: Two NVIDIA GeForce RTX 4090（24G）

### Environment Configuration

This project uses multiple Conda environments to support different stages of feature extraction and model training.
Users only need to install the environments relevant to their workflow.

```bash
# Main environment (model training and inference)
conda env create -f environment/RPSite_diff-environment.yml

# ESM-2 embeddings (optional)
conda env create -f environment/esm2-environment.yml

# HMM profile generation (optional)
conda env create -f environment/hhsuite3-environment.yml

# PSSM generation (optional)
conda env create -f environment/pssm-environment.yml
```

## Dataset and Model

### Datasets

This project evaluates protein–RNA binding site prediction using two widely used benchmark datasets curated from the BioLiP database:

- RNA-495: Training dataset with 495 non-redundant RNA-binding protein chains
- RNA-117: Independent test dataset with 117 protein chains

These datasets have been extensively used in previous studies and provide a reliable benchmark for fair performance comparison.

To facilitate reproducibility, we provide both the datasets and the pre-trained SeqGN-RPBSite models:

- Benchmark datasets (RNA-495 for training, RNA-117 for testing) are stored in `./datasets/`
- The pre-trained SeqGN RPBSite model can be obtained on Google Drive: 

Researchers can use these resources directly to reproduce the results reported in the paper.

## Models

### Input Features

- ESM-2 embeddings: Contextual residue representations generated from the pretrained ESM-2 protein language model.
- PSSM profiles: Evolutionary information derived from Position-Specific Scoring Matrices.
- HMM features: Evolutionary profiles generated using Hidden Markov Models.

### Graph Construction

- Proteins are represented as residue-level graphs, where each node corresponds to an amino acid residue.
- k-nearest neighbor (kNN) feature enhancement is applied to capture local structural patterns.
- A multi-step Graph Attention Network (GAT) is employed to model long-range dependencies between residues and extract contextual and relational information.

### Prediction Module

- A residue-level classifier predicts RNA-binding probabilities for each residue.
- Optionally, an ensemble strategy can be applied by combining models trained in different folds to improve robustness.

### Key Advantages

- Combines sequence and structural information for accurate prediction.
- Captures both local and long-range residue interactions through graph modeling.
- Demonstrates state-of-the-art performance on BioLiP-derived benchmark datasets (RNA-495 training set and RNA-117 independent test set).

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd RPSite
```

### 2. Set Up Environment

See 'Environment Configuration' for details

### 3. Prepare Datasets

```bash
# Download and extract datasets to ./datasets/
# Ensure datasets follow the required format
```

### 4. Feature Extraction and Feature Concatenation

The feature extraction and concatenation pipeline of SeqGN-RPBSite is summarized as follows:

```bash
# Taking the RNA-495_Train dataset as an example
# 1. Extract ESM-2 embeddings
conda activate esm2
python ./ESM-2/esm2_t33_650M_UR50D.py ./datasets/RNA-495_Train.txt
conda deactivate

# 2. Create initial graph features
python ./create_features/protein_graph-feature.py ./ESM-2/esm2-RNA-495_Train_w1000_s500

# 3. Extract PSSM features
conda activate pssm
python ./PSSM/process_pssm.py
conda deactivate

# 4. Concatenate PSSM features with graph features
python create_features/protein_graph-add-pssm.py # Download the pssm_project folder from Google Drive: https://drive.google.com/file/d/1c1CVcxpzZZYgFmWUn1ByHp1mwDV48mxE/view?usp=sharing

# 5. Extract HMM features
conda activate hhsuite3
python HMM/extract_hmm_features_individual.py ./datasets/RNA-495_Train.txt <UniClust30 database path> # The size of the UniCluster30 database used in this study is 393G. Please download it from the Internet
conda deactivate

# 6. Concatenate HMM features
python create_features/protein_graph-add-hmm.py

# 7. Perform k-nearest neighbor (kNN) feature fusion
python create_features/graph_feature_k_fusion.py 
  --graph_dir ./features/graph-feature_with_pssm_hmm 
  --label_file ./datasets/RNA-495_Train.txt 
  --output_dir ./features/graph-feature_k3_with_pssm_hmm 
  --k 3
```

**Notes:**

1. Steps 1.2.3.5 extract individual feature types.
2. Steps 4.6 concatenate features incrementally to form enriched node representations.
3. Step 7 applies k-nearest neighbor (kNN) feature fusion to incorporate local context information from neighboring nodes.

## Usage

### Training

```bash
# Train SeqGN-RPBSite on RNA-495
conda activate RPSite_diff
python train3.py
```

The training script uses `./datasets/RNA-495` as the input dataset and saves models under `./saved_models/`.

### Testing

```bash
# Evaluate ensemble of models
python eval3.py
```

The test script uses `./datasets/RNA-117` as the input dataset.

The pre-trained SeqGN RPBSite model can be obtained on Google Drive: https://drive.google.com/file/d/14MsAeDLyVeAXthrYHWJlxqX3azYgaft0/view?usp=sharing
- Users can select the desired model from the pre-trained model folder, rename the model folder to "saved_madels", and download it to the home directory, and run:
```bash
python eval3.py
```

## Contact

Yaping Fan (fanyaping2023@outlook.com)
Teng Ma (ma7eng@gmail.com)
