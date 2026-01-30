import os

import torch


class BaseConfig:

    DATA_ROOT = './data'
    TRAIN_GRAPH_FEATURE_DIR = './features/graph-feature_k3_with_pssm_hmm'
    TEST_GRAPH_FEATURE_DIR = './features/graph-feature_k3_with_pssm_hmm'
    TRAIN_TXT = './datasets/RNA-495_Train.txt'
    TEST_TXT = './datasets/RNA-117_Test.txt'

    MODEL_TYPE = 'diffusion_gcn'
    INPUT_DIM = 1320
    HIDDEN_DIM = 256
    DROPOUT = 0.3
    NUM_CLASSES = 1
    DIFFUSION_STEPS = 50
    ALPHA = 0.15
    BATCH_SIZE = 32
    LEARNING_RATE = 0.00001
    EPOCHS = 2000
    WEIGHT_DECAY = 1e-5
    POS_WEIGHT = 8.0
    GRAD_CLIP = 1.0
    EARLY_STOP_MONITOR = 'AUC'
    EARLY_STOP_PATIENCE = 20
    EARLY_STOP_DELTA = 0.001
    LR_FACTOR = 0.5
    LR_PATIENCE = 10
    MIN_LR = 1e-6
    DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'
    LOG_DIR = 'RPSite/logs'
    MODEL_SAVE_DIR = 'RPSite/saved_models'
    MODEL_ARCH = 'attention_gat_with_edge'
    HIDDEN_DIMS = [256, 256, 128]
    DIFFUSION_STEPS = 3
    GAT_HEADS = 4
    GIN_LAYERS = 4
    USE_EDGE_ATTR = True
    ACTIVATION = 'leaky_relu'
    GRAD_CLIP = 1.0
    DROPOUT = 0.7
    K_FOLDS = 5
    USE_CROSS_VALIDATION = True
    FOLD_MODEL_DIR = os.path.join(MODEL_SAVE_DIR, 'folds')