"""Project-wide paths, seeds and fixed settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
ANNOT_DIR = DATA_DIR / "annotations"
CACHE_DIR = DATA_DIR / "cache"
SPLITS_DIR = ROOT / "splits"
FEATURES_DIR = ROOT / "features"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"

SEED = 42
VAL_FRACTION = 0.2
N_CLASSES = 37

# Resolutions compared in the preprocessing study, plus the network input size.
HANDCRAFTED_RESOLUTIONS = (128, 96, 64)
NETWORK_RESOLUTION = 224
ALL_RESOLUTIONS = (224, 128, 96, 64)

SPLITS = ("train", "val", "test")

# K-NN grid (Milestone 1, section 7) and mRMR sizes (section 6).
KNN_KS = (3, 5, 9, 15)
KNN_DISTANCES = ("euclidean", "cosine")
MRMR_KS = (20, 50, 100)
BOVW_VOCAB_SIZES = (100, 200, 500)
BOVW_MAX_DESC_PER_IMAGE = 200


# ---------------------------------------------------------------- Milestone 2: classifiers
# Fixed before any run. Every classifier trial, in both stages, shares this protocol.
M2_CLASSIFIERS = ("resnet50", "swin_t", "convnext_tiny")  # convolutional, transformer, our choice
M2_CACHE_SIZE = 256        # images are cached at 256 x 256 (aspect not kept, as in Milestone 1)
M2_INPUT_SIZE = 224        # network input: random crops when training, the whole image resized when evaluating
M2_MAX_EPOCHS = 15         # epoch budget
M2_PATIENCE = 3            # early stopping: stop after 3 epochs without a better VAL accuracy
M2_WARMUP_EPOCHS = 1       # linear warm-up, then cosine decay to 0 over the epoch budget
# Longer schedule: if the chosen setting of a search reaches its best VAL score in the last EXTEND_WITHIN epochs
# of its budget (still improving when the budget ran out), the same setting is trained once more with
# EXTEND_FACTOR times the epochs, and VAL decides between the two runs. Used by steps 2, 4 and 5.
# Added while step 1 was running, before steps 2, 4 and 5 started and before any TEST evaluation.
EXTEND_WITHIN, EXTEND_FACTOR = 2, 2
M2_OPTIMISER = "AdamW"     # loss: cross-entropy with label smoothing; mixed precision (fp16) on CUDA

# Stage 1 (Table 2.1): 8 trials per network, the same 8 settings for all three (same seed).
M2_STAGE1_TRIALS = 8
M2_STAGE1_SEED = 480
M2_STAGE1_SPACE = {"lr": ("log", 1e-5, 1e-3), "weight_decay": ("log", 1e-4, 1e-1), "frozen_stages": ("choice", [0, 1, 2, 3])}
M2_STAGE1_FIXED = {"batch_size": 64, "label_smoothing": 0.1, "dropout": 0.0, "augmentation": "medium"}

# Stage 2 (Table 2.4): random search of at most 30 trials on the best network of stage 1.
M2_STAGE2_TRIALS = 30
M2_STAGE2_SEED = 481
M2_STAGE2_SPACE = {"lr": ("log", 1e-5, 1e-3), "weight_decay": ("log", 1e-4, 1e-1),
                   "frozen_stages": ("choice", [0, 1, 2, 3]), "batch_size": ("choice", [32, 64, 96]),
                   "dropout": ("choice", [0.0, 0.1, 0.3, 0.5]), "label_smoothing": ("choice", [0.0, 0.05, 0.1, 0.2]),
                   "augmentation": ("choice", ["weak", "medium", "strong"])}

# Augmentation strength: minimum crop area (share of the image), colour jitter amount; horizontal flip always.
M2_AUGMENTATION = {"weak": {"min_area": 0.6, "jitter": 0.1},
                   "medium": {"min_area": 0.35, "jitter": 0.2},
                   "strong": {"min_area": 0.15, "jitter": 0.4}}

MODELS_DIR = ROOT / "models"   # checkpoints (git-ignored)

# ---------------------------------------------------------------- Milestone 2: segmentation
SEG_SIZE = 256                 # images and trimaps resized to 256 x 256 (nearest neighbour for the masks)
SEG_CLASSES = ("background", "pet", "border")
# Semantic: DeepLabV3-ResNet50 (COCO-pretrained, VOC labels), new 3-class head, pixel-wise cross-entropy.
SEM_SETTINGS = [{"trial": i, "seed": 600 + i, "lr": lr} for i, lr in enumerate((1e-4, 3e-4, 1e-3))]
SEM_FIXED = {"batch_size": 16, "weight_decay": 1e-4, "augmentation": "weak"}
SEM_MAX_EPOCHS, SEM_PATIENCE = 20, 4   # early stopping on VAL mean IoU
# Instance: Mask R-CNN ResNet-50 FPN (COCO-pretrained), new 2-class heads (pet + background).
# Target: one instance per image, mask = pet + border pixels of the trimap, box = the mask's extent.
INS_SETTINGS = [{"trial": i, "seed": 700 + i, "lr": lr} for i, lr in enumerate((0.005, 0.02))]
INS_FIXED = {"batch_size": 8, "weight_decay": 1e-4, "momentum": 0.9}
INS_MAX_EPOCHS, INS_PATIENCE = 12, 3   # early stopping on VAL mask AP (0.5:0.95)
INS_SCORE_THRESHOLD = 0.5      # detections kept for the pet-IoU comparison; AP uses every detection


def ensure_dirs() -> None:
    for d in (CACHE_DIR, SPLITS_DIR, FEATURES_DIR, TABLES_DIR, FIGURES_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
