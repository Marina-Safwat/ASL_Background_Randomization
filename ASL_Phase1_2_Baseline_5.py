"""
=============================================================================
Quantifying Background Dependence in Static ASL Alphabet Classification
Phase 1 & 2: Baseline Model Training + Grad-CAM Attribution Analysis
Author: Marina Gerges | Course: CSCI 6620 | MTSU

HOW TO RUN ON BABBAGE:
----------------------
1. Install dependencies (first time only):
       pip install grad-cam scikit-learn tqdm seaborn matplotlib --user

2. Run with a seed argument (each seed = one independent run):
       python ASL_Phase1_2_Baseline.py --seed 42
       python ASL_Phase1_2_Baseline.py --seed 123
       python ASL_Phase1_2_Baseline.py --seed 7

   Each run saves to its own folder: ./outputs/run_seed42/
                                     ./outputs/run_seed123/
                                     ./outputs/run_seed7/

3. Or submit as SLURM job (see slurm script at bottom of file):
       sbatch run_asl.slurm

=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================
import os
import sys
import random
import time
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend required on HPC
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, accuracy_score,
                              classification_report, confusion_matrix)
import seaborn as sns
import cv2
from tqdm import tqdm

# Grad-CAM implemented manually — no external library needed
def show_cam_on_image(img_float, cam_map, use_rgb=True):
    """Overlay a Grad-CAM heatmap onto an image. img_float is [0,1] float RGB."""
    import cv2
    # Resize cam_map to match the image spatial dimensions
    h, w = img_float.shape[:2]
    cam_resized = cv2.resize(cam_map, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    if use_rgb:
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = heatmap.astype(np.float32) / 255.0
    overlay = 0.5 * heatmap + 0.5 * img_float
    overlay = np.clip(overlay, 0, 1)
    return np.uint8(255 * overlay)


class GradCAM:
    """
    Minimal Grad-CAM implementation for ResNet-style models.
    Hooks into the target layer to capture activations and gradients.
    """
    def __init__(self, model, target_layers):
        self.model        = model
        self.target_layer = target_layers[0]
        self.activations  = None
        self.gradients    = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, input_tensor, targets=None):
        """
        Compute Grad-CAM maps for a batch of images.
        Returns numpy array of shape [N, H, W] with values in [0, 1].
        """
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)

        # Forward pass
        output = self.model(input_tensor)

        # Use predicted class if no target specified
        if targets is None:
            targets = output.argmax(dim=1)

        # Backward pass — one at a time per image
        cam_maps = []
        for i in range(input_tensor.shape[0]):
            self.model.zero_grad()
            # Re-run forward for this single image to get fresh gradients
            single = input_tensor[i].unsqueeze(0)
            out    = self.model(single)
            score  = out[0, targets[i] if hasattr(targets, '__len__') else targets]
            score.backward(retain_graph=True)

            # Global average pool the gradients over spatial dims
            weights = self.gradients[0].mean(dim=(1, 2), keepdim=True)  # [C,1,1]
            cam     = (weights * self.activations[0]).sum(dim=0)         # [H,W]
            cam     = torch.relu(cam)

            # Normalize to [0, 1]
            cam_min, cam_max = cam.min(), cam.max()
            if cam_max - cam_min > 1e-8:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = torch.zeros_like(cam)

            cam_maps.append(cam.cpu().numpy())

        return np.array(cam_maps)  # [N, H, W]


# =============================================================================
# ARGUMENT PARSING
# Lets you pass --seed from command line so each run is independent
# =============================================================================
parser = argparse.ArgumentParser(description='ASL Baseline Model Training')
parser.add_argument('--seed',       type=int,   default=42,
                    help='Random seed (default: 42). Use different seeds for multiple runs.')
parser.add_argument('--epochs',     type=int,   default=15,
                    help='Number of training epochs (default: 15)')
parser.add_argument('--batch_size', type=int,   default=64,
                    help='Batch size (default: 64, reduce to 32 if out-of-memory)')
parser.add_argument('--lr',         type=float, default=1e-4,
                    help='Learning rate (default: 1e-4)')
parser.add_argument('--data_root',  type=str,   default='/home/mg2de/asl/asl_baseline/data/asl_alphabet/asl_alphabet_train/asl_alphabet_train',
                    help='Path to unzipped ASL dataset folder')
parser.add_argument('--model_type', type=str,   default='baseline',
                    help='Model type label for output naming (default: baseline)')
args = parser.parse_args()


# =============================================================================
# CONFIGURATION
# =============================================================================
SEED        = args.seed
NUM_EPOCHS  = args.epochs
BATCH_SIZE  = args.batch_size
LR          = args.lr
DATA_ROOT   = args.data_root
MODEL_TYPE  = args.model_type

WEIGHT_DECAY = 1e-4
NUM_WORKERS  = 4
IMG_SIZE     = 224
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Each run gets its own output folder named by model type and seed
# e.g. ./outputs/baseline_seed42/
# Use SLURM job ID as the unique run identifier
# This guarantees every submission gets its own folder automatically
SLURM_JOB_ID = os.environ.get("SLURM_JOB_ID", "local")
RUN_NAME     = f"{MODEL_TYPE}_job{SLURM_JOB_ID}"
OUTPUT_DIR = os.path.join('./outputs', RUN_NAME)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =============================================================================
# HELPER
# =============================================================================
def section(title):
    print('\n' + '=' * 60, flush=True)
    print(f'  {title}', flush=True)
    print('=' * 60, flush=True)

def log(msg):
    print(msg, flush=True)


# =============================================================================
# ENVIRONMENT CHECK
# =============================================================================
section(f'RUN: {RUN_NAME}')
log(f'PyTorch:        {torch.__version__}')
log(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    log(f'GPU:            {torch.cuda.get_device_name(0)}')
    log(f'GPU memory:     {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
log(f'Device:         {DEVICE}')
log(f'Seed:           {SEED}')
log(f'SLURM Job ID:   {SLURM_JOB_ID}')
log(f'Output dir:     {OUTPUT_DIR}')
log(f'Grad-CAM:       built-in (no external library needed)')


# =============================================================================
# FIND DATA ROOT
# =============================================================================
section('LOCATING DATASET')

actual_root = None
for root, dirs, _ in os.walk(DATA_ROOT):
    if any(d for d in dirs if len(d) == 1 and d.isalpha()):
        actual_root = root
        break

if actual_root is None:
    raise FileNotFoundError(
        f'Cannot find class subfolders inside {DATA_ROOT}.\n'
        f'Make sure the dataset is unzipped correctly.\n'
        f'Expected: {DATA_ROOT}/A/, B/, C/ ... space/, del/, nothing/'
    )

log(f'Data root: {actual_root}')

# All 29 classes (A-Z + space + del + nothing)
CLASSES      = sorted([d for d in os.listdir(actual_root)
                        if os.path.isdir(os.path.join(actual_root, d))])
NUM_CLASSES  = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}
NOTHING_IDX  = CLASS_TO_IDX.get('nothing', None)

log(f'Classes ({NUM_CLASSES}): {CLASSES}')
log(f'"nothing" index: {NOTHING_IDX} (excluded from BRS)')

total = sum(
    len([f for f in os.listdir(os.path.join(actual_root, c))
         if f.lower().endswith(('.jpg','.jpeg','.png'))])
    for c in CLASSES
)
log(f'Total images: {total:,}')

# Sample grid — only save once (seed 42 run)
fig_path = os.path.join(OUTPUT_DIR, 'figure2_sample_images.png')
cols = 6
rows = (NUM_CLASSES + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
axes = axes.flatten()
for i, cls in enumerate(CLASSES):
    img_file = os.listdir(os.path.join(actual_root, cls))[0]
    img = mpimg.imread(os.path.join(actual_root, cls, img_file))
    axes[i].imshow(img)
    axes[i].set_title(cls, fontsize=9, fontweight='bold')
    axes[i].axis('off')
for j in range(i+1, len(axes)):
    axes[j].axis('off')
plt.suptitle('Sample ASL Images — All 29 Classes', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Figure 2 saved: {fig_path}')


# =============================================================================
# STRATIFIED SPLIT
# =============================================================================
section('DATASET SPLIT')

all_paths, all_labels = [], []
for cls in CLASSES:
    for fname in os.listdir(os.path.join(actual_root, cls)):
        if fname.lower().endswith(('.jpg','.jpeg','.png')):
            all_paths.append(os.path.join(actual_root, cls, fname))
            all_labels.append(CLASS_TO_IDX[cls])

log(f'Total: {len(all_paths):,}')

tvp, test_paths, tvl, test_labels = train_test_split(
    all_paths, all_labels,
    test_size=TEST_RATIO, stratify=all_labels, random_state=SEED)

rel_val = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
train_paths, val_paths, train_labels, val_labels = train_test_split(
    tvp, tvl,
    test_size=rel_val, stratify=tvl, random_state=SEED)

log(f'Train:      {len(train_paths):,} ({len(train_paths)/len(all_paths)*100:.1f}%)')
log(f'Validation: {len(val_paths):,} ({len(val_paths)/len(all_paths)*100:.1f}%)')
log(f'Test:       {len(test_paths):,} ({len(test_paths)/len(all_paths)*100:.1f}%)')

# Save split indices so Phase 3 uses the exact same test set
split_info = {
    'seed':        SEED,
    'train_paths': train_paths,
    'val_paths':   val_paths,
    'test_paths':  test_paths,
    'train_labels': train_labels,
    'val_labels':   val_labels,
    'test_labels':  test_labels,
    'classes':      CLASSES,
}
with open(os.path.join(OUTPUT_DIR, 'split_info.json'), 'w') as f:
    json.dump(split_info, f)
log('Split saved to split_info.json')


# =============================================================================
# DATASET AND DATALOADERS
# =============================================================================
section('BUILDING DATALOADERS')

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomResizedCrop(size=IMG_SIZE, scale=(0.85, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])


class ASLDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths; self.labels = labels; self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


train_dataset = ASLDataset(train_paths, train_labels, train_transform)
val_dataset   = ASLDataset(val_paths,   val_labels,   eval_transform)
test_dataset  = ASLDataset(test_paths,  test_labels,  eval_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)

log(f'Train batches: {len(train_loader)}')
log(f'Val batches:   {len(val_loader)}')
log(f'Test batches:  {len(test_loader)}')


# =============================================================================
# MODEL
# =============================================================================
section('BUILDING MODEL')


def build_resnet18(num_classes):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model   = models.resnet18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.fc.in_features, num_classes)
    )
    return model


model = build_resnet18(NUM_CLASSES).to(DEVICE)
total     = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f'Total params:     {total:,}')
log(f'Trainable params: {trainable:,}')
log(f'Output classes:   {NUM_CLASSES}')


# =============================================================================
# LOSS / OPTIMIZER / SCHEDULER
# =============================================================================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3)


# =============================================================================
# TRAIN / EVAL FUNCTIONS
# =============================================================================
def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    running_loss = correct = total = 0
    for i, (imgs, lbls) in enumerate(loader):
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, lbls)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        correct      += (out.argmax(1) == lbls).sum().item()
        total        += imgs.size(0)
        if (i+1) % 100 == 0:
            log(f'  Epoch {epoch} | Batch {i+1}/{len(loader)} | '
                f'loss={running_loss/total:.4f} acc={correct/total*100:.2f}%')
    return running_loss / total, correct / total


def evaluate(model, loader, device, name='Val'):
    model.eval()
    all_preds, all_true = [], []
    running_loss = total = 0
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            out  = model(imgs)
            loss = criterion(out, lbls)
            running_loss += loss.item() * imgs.size(0)
            total        += imgs.size(0)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_true.extend(lbls.cpu().numpy())
    avg_loss = running_loss / total
    acc      = accuracy_score(all_true, all_preds)
    mf1      = f1_score(all_true, all_preds, average='macro')
    log(f'  [{name}] loss={avg_loss:.4f} acc={acc*100:.2f}% macro-F1={mf1:.4f}')
    return avg_loss, acc, mf1, all_preds, all_true


# =============================================================================
# TRAINING LOOP
# =============================================================================
section('TRAINING')
log(f'Epochs: {NUM_EPOCHS} | Images: {len(train_dataset):,} | Batch: {BATCH_SIZE}')

history = {k: [] for k in ['train_loss','train_acc','val_loss','val_acc','val_f1']}
best_val_acc    = 0.0
best_model_path = os.path.join(OUTPUT_DIR, f'model_best_{RUN_NAME}.pth')
t0 = time.time()

for epoch in range(1, NUM_EPOCHS + 1):
    t1 = time.time()
    log(f'\n--- Epoch {epoch}/{NUM_EPOCHS} ---')

    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, epoch)
    log(f'  [Train] loss={tr_loss:.4f} acc={tr_acc*100:.2f}%')

    vl_loss, vl_acc, vl_f1, _, _ = evaluate(model, val_loader, DEVICE, 'Val')
    scheduler.step(vl_loss)

    if vl_acc > best_val_acc:
        best_val_acc = vl_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict':     model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc':  vl_acc,
            'val_f1':   vl_f1,
            'run_name': RUN_NAME,
            'config': {
                'num_classes': NUM_CLASSES,
                'img_size':    IMG_SIZE,
                'seed':        SEED,
                'model_type':  MODEL_TYPE,
                'classes':     CLASSES
            }
        }, best_model_path)
        log(f'  ** Best saved: val_acc={vl_acc*100:.2f}% -> {best_model_path}')

    history['train_loss'].append(tr_loss)
    history['train_acc'].append(tr_acc)
    history['val_loss'].append(vl_loss)
    history['val_acc'].append(vl_acc)
    history['val_f1'].append(vl_f1)
    log(f'  Epoch time: {(time.time()-t1)/60:.1f} min')

log(f'\nTotal training time: {(time.time()-t0)/60:.1f} min')
log(f'Best val accuracy: {best_val_acc*100:.2f}%')

# Save history
with open(os.path.join(OUTPUT_DIR, f'history_{RUN_NAME}.json'), 'w') as f:
    json.dump(history, f)


# =============================================================================
# TRAINING CURVES
# =============================================================================
section('TRAINING CURVES')

ep = range(1, NUM_EPOCHS + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(ep, history['train_loss'], 'b-o', label='Train', lw=2, ms=4)
axes[0].plot(ep, history['val_loss'],   'r-o', label='Val',   lw=2, ms=4)
axes[0].set(xlabel='Epoch', ylabel='Loss',
            title=f'Loss — {RUN_NAME}')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(ep, [a*100 for a in history['train_acc']], 'b-o', label='Train', lw=2, ms=4)
axes[1].plot(ep, [a*100 for a in history['val_acc']],   'r-o', label='Val',   lw=2, ms=4)
axes[1].set(xlabel='Epoch', ylabel='Accuracy (%)',
            title=f'Accuracy — {RUN_NAME}')
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.suptitle(f'Training History — {RUN_NAME}', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
curve_path = os.path.join(OUTPUT_DIR, f'figure5_training_curves_{RUN_NAME}.png')
plt.savefig(curve_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Training curves saved: {curve_path}')


# =============================================================================
# TEST SET EVALUATION
# =============================================================================
section('TEST SET EVALUATION')

ckpt = torch.load(best_model_path, map_location=DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
log(f'Loaded best checkpoint from epoch {ckpt["epoch"]}')

log('Evaluating on held-out test set...')
test_loss, test_acc, test_f1, test_preds, test_true = evaluate(
    model, test_loader, DEVICE, 'TEST SET')

log('\n' + '='*50)
log(f'TEST RESULTS — {RUN_NAME}')
log('='*50)
log(f'  Test Accuracy: {test_acc*100:.2f}%')
log(f'  Test Macro-F1: {test_f1:.4f}')
log(f'  Test Loss:     {test_loss:.4f}')
log('='*50)

report_str = classification_report(test_true, test_preds, target_names=CLASSES)
log(report_str)

results_path = os.path.join(OUTPUT_DIR, f'test_results_{RUN_NAME}.txt')
with open(results_path, 'w') as f:
    f.write(f'Run:           {RUN_NAME}\n')
    f.write(f'Seed:          {SEED}\n')
    f.write(f'Test Accuracy: {test_acc*100:.4f}%\n')
    f.write(f'Test Macro-F1: {test_f1:.6f}\n')
    f.write(f'Test Loss:     {test_loss:.6f}\n\n')
    f.write('Per-class report:\n')
    f.write(report_str)
log(f'Results saved: {results_path}')

# Save numeric results as JSON for easy aggregation across runs
metrics_path = os.path.join(OUTPUT_DIR, f'metrics_{RUN_NAME}.json')
with open(metrics_path, 'w') as f:
    json.dump({
        'run_name':   RUN_NAME,
        'seed':       SEED,
        'model_type': MODEL_TYPE,
        'test_acc':   test_acc,
        'test_f1':    test_f1,
        'test_loss':  test_loss,
        'best_val_acc': best_val_acc,
    }, f, indent=2)
log(f'Metrics JSON saved: {metrics_path}')


# =============================================================================
# CONFUSION MATRIX
# =============================================================================
section('CONFUSION MATRIX')

cm      = confusion_matrix(test_true, test_preds)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

fig, ax = plt.subplots(figsize=(18, 16))
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=CLASSES, yticklabels=CLASSES,
            ax=ax, linewidths=0.3, annot_kws={'size': 7})
ax.set_xlabel('Predicted', fontsize=13, fontweight='bold')
ax.set_ylabel('True',      fontsize=13, fontweight='bold')
ax.set_title(f'Normalized Confusion Matrix — {RUN_NAME}', fontsize=14, fontweight='bold')
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, f'figure8_confusion_matrix_{RUN_NAME}.png')
plt.savefig(cm_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Confusion matrix saved: {cm_path}')


# =============================================================================
# GRAD-CAM VISUALIZATIONS
# =============================================================================
section('GRAD-CAM VISUALIZATIONS')

cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

sample_pil, sample_tensors, sample_cls = [], [], []
gradcam_classes = [c for c in CLASSES if c != 'nothing'][:10]

for cls in gradcam_classes:
    cls_dir = os.path.join(actual_root, cls)
    imgs = [f for f in os.listdir(cls_dir)
            if f.lower().endswith(('.jpg','.jpeg','.png'))]
    for fname in imgs[:2]:
        pil = Image.open(os.path.join(cls_dir, fname)).convert('RGB').resize(
            (IMG_SIZE, IMG_SIZE))
        sample_pil.append(pil)
        sample_tensors.append(eval_transform(pil))
        sample_cls.append(cls)

batch    = torch.stack(sample_tensors)
model.eval()
cam_maps = cam(input_tensor=batch.to(DEVICE))

n = len(sample_pil)
fig, axes = plt.subplots(n, 2, figsize=(10, n * 2.5))
for i, (pil, cmap, cls) in enumerate(zip(sample_pil, cam_maps, sample_cls)):
    img_np  = np.array(pil).astype(np.float32) / 255.0
    overlay = show_cam_on_image(img_np, cmap, use_rgb=True)
    axes[i,0].imshow(pil);     axes[i,0].set_title(f'Original: {cls}', fontsize=9)
    axes[i,0].axis('off')
    axes[i,1].imshow(overlay); axes[i,1].set_title('Grad-CAM', fontsize=9)
    axes[i,1].axis('off')

plt.suptitle(f'Grad-CAM — {RUN_NAME}\nRed=High Attention | Blue=Low Attention',
             fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
gcam_path = os.path.join(OUTPUT_DIR, f'figure9_gradcam_{RUN_NAME}.png')
plt.savefig(gcam_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Grad-CAM saved: {gcam_path}')


# =============================================================================
# BACKGROUND RELIANCE SCORE (BRS)
# 'nothing' class excluded — no hand present in those images
# =============================================================================
section('BACKGROUND RELIANCE SCORE (BRS)')


def get_skin_mask(pil_img, size=224):
    arr  = np.array(pil_img.resize((size, size)))
    bgr  = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo   = np.array([0,  20,  70],  dtype=np.uint8)
    hi   = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lo, hi)
    k    = np.ones((7,7), np.uint8)
    mask = cv2.dilate(mask, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return (mask > 0).astype(np.float32)


valid = [(p, l) for p, l in zip(test_paths, test_labels) if l != NOTHING_IDX]
idx   = np.random.choice(len(valid), min(500, len(valid)), replace=False)
log(f'Computing BRS on {len(idx)} images (nothing excluded)...')

brs_scores = []
for i in tqdm(idx, desc='BRS'):
    path, _ = valid[i]
    pil  = Image.open(path).convert('RGB')
    t    = eval_transform(pil).unsqueeze(0).to(DEVICE)
    cmap = cam(input_tensor=t)[0]
    mask = get_skin_mask(pil, size=cmap.shape[0])
    brs_scores.append(float((cmap * (1.0 - mask)).sum() / (cmap.sum() + 1e-8)))

brs_mean = float(np.mean(brs_scores))
brs_std  = float(np.std(brs_scores))

log(f'\n  Mean BRS: {brs_mean:.4f}  ({brs_mean*100:.1f}% attention outside hand)')
log(f'  Std  BRS: {brs_std:.4f}')

brs_path = os.path.join(OUTPUT_DIR, f'brs_{RUN_NAME}.txt')
with open(brs_path, 'w') as f:
    f.write(f'Mean BRS: {brs_mean:.6f}\n')
    f.write(f'Std  BRS: {brs_std:.6f}\n')
    f.write(f'n=500 (nothing excluded)\n')
log(f'BRS saved: {brs_path}')

# Add BRS to metrics JSON
with open(metrics_path) as f:
    metrics = json.load(f)
metrics['brs_mean'] = brs_mean
metrics['brs_std']  = brs_std
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)

# BRS histogram
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(brs_scores, bins=40, color='steelblue', edgecolor='white', alpha=0.85)
ax.axvline(brs_mean, color='red', lw=2.5, ls='--', label=f'Mean={brs_mean:.3f}')
ax.axvline(brs_mean+brs_std, color='orange', lw=1.5, ls=':', label='Mean+/-1SD')
ax.axvline(brs_mean-brs_std, color='orange', lw=1.5, ls=':')
ax.set(xlabel='Background Reliance Score', ylabel='Count',
       title=f'BRS Distribution — {RUN_NAME}')
ax.legend(); ax.grid(alpha=0.3)
ax.text(0.98, 0.95, f'Mean:{brs_mean:.3f}\nStd:{brs_std:.3f}\nn=500',
        transform=ax.transAxes, ha='right', va='top',
        bbox=dict(boxstyle='round', fc='lightyellow', alpha=0.8), fontsize=11)
plt.tight_layout()
brs_fig_path = os.path.join(OUTPUT_DIR, f'figure6_brs_{RUN_NAME}.png')
plt.savefig(brs_fig_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'BRS histogram saved: {brs_fig_path}')


# =============================================================================
# FINAL SUMMARY
# =============================================================================
section('SUMMARY')

summary = f"""
RUN: {RUN_NAME}
{'='*55}
SLURM Job ID:   {SLURM_JOB_ID}
Seed:           {SEED}
Model:          ResNet-18 (pretrained ImageNet)
Classes:        {NUM_CLASSES}
Epochs:         {NUM_EPOCHS}
Image size:     {IMG_SIZE}x{IMG_SIZE}
Batch size:     {BATCH_SIZE}
Learning rate:  {LR}

SPLIT
  Train:        {len(train_paths):,}
  Validation:   {len(val_paths):,}
  Test:         {len(test_paths):,}

RESULTS
  Best Val Acc:  {best_val_acc*100:.2f}%
  Test Accuracy: {test_acc*100:.2f}%
  Test Macro-F1: {test_f1:.4f}
  Test Loss:     {test_loss:.4f}
  BRS Mean:      {f'{brs_mean:.4f}' if brs_mean is not None else 'N/A'}
  BRS Std:       {f'{brs_std:.4f}'  if brs_std  is not None else 'N/A'}

OUTPUT FOLDER: {OUTPUT_DIR}/
  model_best_{RUN_NAME}.pth
  metrics_{RUN_NAME}.json          <- use this to aggregate across runs
  test_results_{RUN_NAME}.txt
  history_{RUN_NAME}.json
  split_info.json
  figure2_sample_images.png
  figure5_training_curves_{RUN_NAME}.png
  figure6_brs_{RUN_NAME}.png
  figure8_confusion_matrix_{RUN_NAME}.png
  figure9_gradcam_{RUN_NAME}.png
"""

log(summary)
with open(os.path.join(OUTPUT_DIR, f'SUMMARY_{RUN_NAME}.txt'), 'w') as f:
    f.write(summary)

log('Phase 1 & 2 complete!')
log(f'To run again with a different seed:')
log(f'  python ASL_Phase1_2_Baseline.py --seed 123')
log(f'  python ASL_Phase1_2_Baseline.py --seed 7')


# =============================================================================
# SLURM SCRIPT — save as run_asl.slurm and submit with: sbatch run_asl.slurm
# To run 3 seeds automatically, submit 3 jobs:
#   sbatch run_asl.slurm 42
#   sbatch run_asl.slurm 123
#   sbatch run_asl.slurm 7
# =============================================================================
"""
#!/bin/bash
#SBATCH --job-name=asl_baseline
#SBATCH --output=slurm_baseline_%j.log
#SBATCH --error=slurm_baseline_%j.err
# %j is automatically replaced by SLURM with the job ID
# The Python script reads SLURM_JOB_ID from the environment
# so every run saves to its own folder: outputs/baseline_jobXXXXX/
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --partition=research

SEED=${1:-42}   # optional: pass a seed as first argument, e.g.: sbatch run_asl.slurm 123
module load python3
module load cuda

# SLURM_JOB_ID is automatically set by SLURM — no need to pass it manually
python ASL_Phase1_2_Baseline.py --seed $SEED
# Output folder will be: outputs/baseline_job{SLURM_JOB_ID}/
"""
