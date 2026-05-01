"""
=============================================================================
Quantifying Background Dependence in Static ASL Alphabet Classification
Phase 3: Background Randomization + Randomized Model Training
Author: Marina Gerges | Course: CSCI 6620 | MTSU

WHAT THIS SCRIPT DOES:
  1. Downloads MS-COCO 2017 validation images as background pool (~1 GB)
  2. Generates HSV skin-tone segmentation masks for every training image
  3. Replaces background pixels with randomly sampled COCO scenes
  4. Saves the randomized dataset to disk
  5. Trains a second ResNet-18 on the randomized dataset (same architecture/settings)
  6. Evaluates on the SAME held-out test set as Phase 2 (fair comparison)
  7. Runs Grad-CAM and BRS on the randomized model
  8. Produces all comparison figures for the paper

HOW TO RUN:
  Update asl.sh to point to this script:
      srun apptainer exec --nv /home/shared/sif/csci-2025-Fall.sif python3 ASL_Phase3_Randomized.py

  Outputs go to: ./outputs/randomized_job{SLURM_JOB_ID}/

IMPORTANT:
  This script loads the SAME train/val/test split from Phase 2 via split_info.json
  so the test set is identical — results are directly comparable.
  Point PHASE2_OUTPUT_DIR to your best Phase 2 run folder.
=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================
import os, sys, random, time, json, shutil, urllib.request, zipfile, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import cv2
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
import seaborn as sns
from tqdm import tqdm


# =============================================================================
# ARGUMENT PARSING
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--seed',       type=int,   default=42)
parser.add_argument('--epochs',     type=int,   default=15)
parser.add_argument('--batch_size', type=int,   default=64)
parser.add_argument('--lr',         type=float, default=1e-4)
parser.add_argument('--data_root',  type=str,
    default='/home/mg2de/asl/asl_baseline/data/asl_alphabet/asl_alphabet_train/asl_alphabet_train')

args = parser.parse_args()

# =============================================================================
# CONFIGURATION
# =============================================================================
SEED         = args.seed
NUM_EPOCHS   = args.epochs
BATCH_SIZE   = args.batch_size
LR           = args.lr
DATA_ROOT    = args.data_root
WEIGHT_DECAY = 1e-4
NUM_WORKERS  = 2        # reduced from 4 — avoids DataLoader warning on this node
IMG_SIZE     = 224
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Background pool settings
COCO_DIR     = '/home/mg2de/coco_backgrounds'
COCO_ZIP_URL = 'http://images.cocodataset.org/zips/val2017.zip'
MIN_BACKGROUNDS = 100   # minimum number of COCO images required

# Output folder named by SLURM job ID
SLURM_JOB_ID = os.environ.get('SLURM_JOB_ID', 'local')
RUN_NAME     = f"randomized_job{SLURM_JOB_ID}"
OUTPUT_DIR   = os.path.join('./outputs', RUN_NAME)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Randomized dataset cache folder
RAND_CACHE   = os.path.join('./outputs', 'randomized_dataset_cache')
os.makedirs(RAND_CACHE, exist_ok=True)

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =============================================================================
# HELPERS
# =============================================================================
def section(title):
    print('\n' + '='*60, flush=True)
    print(f'  {title}', flush=True)
    print('='*60, flush=True)

def log(msg):
    print(msg, flush=True)


# =============================================================================
# ENVIRONMENT
# =============================================================================
section(f'PHASE 3 — {RUN_NAME}')
log(f'PyTorch:      {torch.__version__}')
log(f'CUDA:         {torch.cuda.is_available()}')
if torch.cuda.is_available():
    log(f'GPU:          {torch.cuda.get_device_name(0)}')
log(f'Device:       {DEVICE}')
log(f'Seed:         {SEED}')
log(f'SLURM Job ID: {SLURM_JOB_ID}')
log(f'Output dir:   {OUTPUT_DIR}')


# =============================================================================
# SECTION 1: DOWNLOAD MS-COCO BACKGROUNDS
# Downloads COCO val2017 (~1 GB, 5000 diverse real-world images)
# Only downloads if not already present
# =============================================================================
section('BACKGROUND POOL — MS-COCO val2017')

coco_images_dir = os.path.join(COCO_DIR, 'val2017')
os.makedirs(COCO_DIR, exist_ok=True)

existing = []
if os.path.exists(coco_images_dir):
    existing = [f for f in os.listdir(coco_images_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if len(existing) >= MIN_BACKGROUNDS:
    log(f'COCO already downloaded: {len(existing)} images at {coco_images_dir}')
    coco_image_paths = [os.path.join(coco_images_dir, f) for f in existing]
else:
    log(f'Downloading MS-COCO val2017 from {COCO_ZIP_URL}')
    log('This is ~1 GB and may take 5-10 minutes...')
    zip_path = os.path.join(COCO_DIR, 'val2017.zip')

    # Download with progress
    def reporthook(count, block_size, total_size):
        if total_size > 0 and count % 500 == 0:
            pct = min(count * block_size / total_size * 100, 100)
            log(f'  Downloading... {pct:.1f}%')

    urllib.request.urlretrieve(COCO_ZIP_URL, zip_path, reporthook)
    log('Download complete. Unzipping...')

    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(COCO_DIR)
    os.remove(zip_path)
    log('Unzip complete. Zip file removed.')

    coco_image_paths = [
        os.path.join(coco_images_dir, f)
        for f in os.listdir(coco_images_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]

log(f'Background pool size: {len(coco_image_paths)} COCO images')


# =============================================================================
# SECTION 2: FIND DATA ROOT AND CLASSES
# =============================================================================
section('LOCATING DATASET')

actual_root = None
for root, dirs, _ in os.walk(DATA_ROOT):
    if any(d for d in dirs if len(d) == 1 and d.isalpha()):
        actual_root = root
        break
if actual_root is None:
    actual_root = DATA_ROOT  # use directly if it already contains class folders

CLASSES      = sorted([d for d in os.listdir(actual_root)
                        if os.path.isdir(os.path.join(actual_root, d))])
NUM_CLASSES  = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}
NOTHING_IDX  = CLASS_TO_IDX.get('nothing', None)

log(f'Data root:   {actual_root}')
log(f'Classes ({NUM_CLASSES}): {CLASSES}')
log(f'"nothing" index: {NOTHING_IDX} (excluded from BRS)')


# =============================================================================
# SECTION 3: LOAD SPLIT FROM PHASE 2 (or create fresh)
# Using the same test set as Phase 2 is critical for fair comparison
# =============================================================================
section('DATASET SPLIT')

from sklearn.model_selection import train_test_split

# Fixed seed = 42 for the split across ALL runs (both baseline and randomized)
# This guarantees every run — regardless of SLURM job ID or training seed —
# uses the exact same train/val/test partition for fair comparison.
SPLIT_SEED = 42

all_paths, all_labels = [], []
for cls in CLASSES:
    for fname in os.listdir(os.path.join(actual_root, cls)):
        if fname.lower().endswith(('.jpg','.jpeg','.png')):
            all_paths.append(os.path.join(actual_root, cls, fname))
            all_labels.append(CLASS_TO_IDX[cls])

tvp, test_paths, tvl, test_labels = train_test_split(
    all_paths, all_labels, test_size=TEST_RATIO,
    stratify=all_labels, random_state=SPLIT_SEED)
rel_val = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
train_paths, val_paths, train_labels, val_labels = train_test_split(
    tvp, tvl, test_size=rel_val, stratify=tvl, random_state=SPLIT_SEED)

log(f'Split seed: {SPLIT_SEED} (fixed — identical across all runs)')

log(f'Train:      {len(train_paths):,}')
log(f'Validation: {len(val_paths):,}')
log(f'Test:       {len(test_paths):,}')


# =============================================================================
# SECTION 4: SEGMENTATION + BACKGROUND REPLACEMENT
# Uses HSV skin-tone detection to isolate the hand region, then replaces
# everything outside the hand mask with a randomly sampled COCO image.
# This is the core of Plan A (Section 4.1.2 of your proposal).
# =============================================================================
section('BACKGROUND RANDOMIZATION')


def get_hand_mask(img_bgr):
    """
    HSV skin-tone segmentation mask.
    Returns binary mask: 1 = hand, 0 = background.
    Morphological operations clean up noise and fill holes.
    """
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lo   = np.array([0,  20,  70],  dtype=np.uint8)
    hi   = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lo, hi)
    k    = np.ones((9, 9), np.uint8)
    mask = cv2.dilate(mask, k, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask


def replace_background(asl_img_path, bg_pool, target_size=224):
    """
    1. Load ASL image and resize to target_size x target_size
    2. Generate hand mask via HSV skin detection
    3. Load a random background from bg_pool and resize
    4. Composite: keep hand pixels, replace background pixels with COCO image
    Returns: PIL Image of the composited result
    """
    # Load and resize ASL image
    asl_pil = Image.open(asl_img_path).convert('RGB')
    asl_pil = asl_pil.resize((target_size, target_size), Image.BILINEAR)
    asl_np  = np.array(asl_pil)
    asl_bgr = cv2.cvtColor(asl_np, cv2.COLOR_RGB2BGR)

    # Get hand mask
    mask = get_hand_mask(asl_bgr)  # 0 or 255

    # Load random background
    bg_path = random.choice(bg_pool)
    bg_pil  = Image.open(bg_path).convert('RGB')
    bg_pil  = bg_pil.resize((target_size, target_size), Image.BILINEAR)
    bg_np   = np.array(bg_pil)

    # Composite: hand pixels from ASL, background pixels from COCO
    mask_3ch = np.stack([mask, mask, mask], axis=2) / 255.0
    composited = (asl_np * mask_3ch + bg_np * (1.0 - mask_3ch)).astype(np.uint8)

    return Image.fromarray(composited)


def build_randomized_dataset(paths, labels, bg_pool, cache_dir, split_name,
                              target_size=224, force_rebuild=False):
    """
    Creates background-randomized versions of all images in paths.
    Saves to cache_dir/split_name/ so we don't redo this every run.
    Returns list of (new_path, label) pairs.
    """
    out_dir = os.path.join(cache_dir, split_name)

    # Check if already built
    if not force_rebuild and os.path.exists(out_dir):
        existing = []
        for cls_name in os.listdir(out_dir):
            cls_d = os.path.join(out_dir, cls_name)
            if os.path.isdir(cls_d):
                for f in os.listdir(cls_d):
                    if f.endswith('.jpg'):
                        existing.append((os.path.join(cls_d, f),
                                         CLASS_TO_IDX.get(cls_name, 0)))
        if len(existing) >= len(paths) * 0.99:
            log(f'  Cache found: {len(existing)} images in {out_dir}')
            ep, el = zip(*existing)
            return list(ep), list(el)

    log(f'  Building randomized {split_name} set ({len(paths):,} images)...')
    os.makedirs(out_dir, exist_ok=True)

    new_paths, new_labels = [], []
    errors = 0

    for i, (src_path, label) in enumerate(
            tqdm(zip(paths, labels), total=len(paths),
                 desc=f'  Randomizing {split_name}')):

        cls_name = IDX_TO_CLASS[label]
        cls_out  = os.path.join(out_dir, cls_name)
        os.makedirs(cls_out, exist_ok=True)

        fname    = f'{i:06d}.jpg'
        out_path = os.path.join(cls_out, fname)

        try:
            composited = replace_background(src_path, bg_pool, target_size)
            composited.save(out_path, quality=95)
            new_paths.append(out_path)
            new_labels.append(label)
        except Exception as e:
            errors += 1
            # Fall back to original image if compositing fails
            shutil.copy(src_path, out_path)
            new_paths.append(out_path)
            new_labels.append(label)

        if (i + 1) % 5000 == 0:
            log(f'    {i+1:,}/{len(paths):,} done')

    log(f'  Done. {len(new_paths):,} images saved. Errors (used original): {errors}')
    return new_paths, new_labels


# Build train and val randomized sets
# (Test set is NOT randomized — we evaluate both models on the same original test set)
log('Building randomized TRAINING set...')
rand_train_paths, rand_train_labels = build_randomized_dataset(
    train_paths, train_labels, coco_image_paths,
    RAND_CACHE, 'train', target_size=IMG_SIZE)

log('Building randomized VALIDATION set...')
rand_val_paths, rand_val_labels = build_randomized_dataset(
    val_paths, val_labels, coco_image_paths,
    RAND_CACHE, 'val', target_size=IMG_SIZE)

# Save sample composites for Figure 4 (background randomization procedure)
log('Saving sample composited images (Figure 4)...')
sample_classes = [c for c in CLASSES[:6] if c != 'nothing']
fig, axes = plt.subplots(len(sample_classes), 3, figsize=(12, len(sample_classes) * 3))

for row, cls in enumerate(sample_classes):
    # Original
    cls_dir  = os.path.join(actual_root, cls)
    orig_img = Image.open(os.path.join(cls_dir,
                 os.listdir(cls_dir)[0])).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    # Mask
    arr  = np.array(orig_img)
    bgr  = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    mask = get_hand_mask(bgr)
    # Composited
    comp = replace_background(
        os.path.join(cls_dir, os.listdir(cls_dir)[0]),
        coco_image_paths, IMG_SIZE)

    axes[row, 0].imshow(orig_img)
    axes[row, 0].set_title(f'Original: {cls}', fontsize=9, fontweight='bold')
    axes[row, 0].axis('off')
    axes[row, 1].imshow(mask, cmap='gray')
    axes[row, 1].set_title('Hand Mask (HSV)', fontsize=9)
    axes[row, 1].axis('off')
    axes[row, 2].imshow(comp)
    axes[row, 2].set_title('Randomized BG', fontsize=9)
    axes[row, 2].axis('off')

plt.suptitle('Figure 4 — Background Randomization Procedure\n'
             'Left: Original | Middle: Hand Mask | Right: COCO Background',
             fontsize=12, fontweight='bold')
plt.tight_layout()
fig4_path = os.path.join(OUTPUT_DIR, 'figure4_background_randomization.png')
plt.savefig(fig4_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Figure 4 saved: {fig4_path}')


# =============================================================================
# SECTION 5: DATASET AND DATALOADERS
# Randomized images are already resized to 224x224 and saved to disk.
# We still apply augmentation on top during training.
# =============================================================================
section('BUILDING DATALOADERS')

# Training augmentation applied ON TOP of the already-randomized images
rand_train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomResizedCrop(size=IMG_SIZE, scale=(0.85, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

# Evaluation: original test images (no randomization — same as Phase 2)
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])


class ASLDataset(torch.utils.data.Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths; self.labels = labels; self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


train_dataset = ASLDataset(rand_train_paths, rand_train_labels, rand_train_transform)
val_dataset   = ASLDataset(rand_val_paths,   rand_val_labels,   eval_transform)
test_dataset  = ASLDataset(test_paths,        test_labels,       eval_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)

log(f'Train batches (randomized): {len(train_loader)}')
log(f'Val batches (randomized):   {len(val_loader)}')
log(f'Test batches (original):    {len(test_loader)}  <-- same as Phase 2')


# =============================================================================
# SECTION 6: MODEL — identical architecture to Phase 2 baseline
# =============================================================================
section('BUILDING MODEL (same as baseline)')


def build_resnet18(num_classes):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model   = models.resnet18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.fc.in_features, num_classes)
    )
    return model


model = build_resnet18(NUM_CLASSES).to(DEVICE)
log(f'Total params:     {sum(p.numel() for p in model.parameters()):,}')
log(f'Output classes:   {NUM_CLASSES}')

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3)


# =============================================================================
# SECTION 7: TRAIN / EVAL FUNCTIONS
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
            log(f'  Ep{epoch} Batch {i+1}/{len(loader)} '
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
    acc  = accuracy_score(all_true, all_preds)
    mf1  = f1_score(all_true, all_preds, average='macro')
    log(f'  [{name}] loss={avg_loss:.4f} acc={acc*100:.2f}% macro-F1={mf1:.4f}')
    return avg_loss, acc, mf1, all_preds, all_true


# =============================================================================
# SECTION 8: TRAINING LOOP
# =============================================================================
section('TRAINING RANDOMIZED MODEL')
log(f'Epochs: {NUM_EPOCHS} | Batch: {BATCH_SIZE} | LR: {LR}')

history = {k: [] for k in ['train_loss','train_acc','val_loss','val_acc','val_f1']}
best_val_acc    = 0.0
best_model_path = os.path.join(OUTPUT_DIR, f'model_best_{RUN_NAME}.pth')
t0 = time.time()

for epoch in range(1, NUM_EPOCHS + 1):
    t1 = time.time()
    log(f'\n--- Epoch {epoch}/{NUM_EPOCHS} ---')

    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, epoch)
    log(f'  [Train] loss={tr_loss:.4f} acc={tr_acc*100:.2f}%')

    vl_loss, vl_acc, vl_f1, _, _ = evaluate(model, val_loader, DEVICE, 'Val (randomized)')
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
            'config': {'num_classes': NUM_CLASSES, 'img_size': IMG_SIZE,
                       'seed': SEED, 'model_type': 'randomized', 'classes': CLASSES}
        }, best_model_path)
        log(f'  ** Best saved: val_acc={vl_acc*100:.2f}%')

    history['train_loss'].append(tr_loss)
    history['train_acc'].append(tr_acc)
    history['val_loss'].append(vl_loss)
    history['val_acc'].append(vl_acc)
    history['val_f1'].append(vl_f1)
    log(f'  Epoch time: {(time.time()-t1)/60:.1f} min')

log(f'\nTotal training time: {(time.time()-t0)/60:.1f} min')
with open(os.path.join(OUTPUT_DIR, f'history_{RUN_NAME}.json'), 'w') as f:
    json.dump(history, f)


# =============================================================================
# SECTION 9: TEST SET EVALUATION
# Evaluated on the ORIGINAL (non-randomized) test set for fair comparison
# =============================================================================
section('TEST SET EVALUATION (original test images)')

ckpt = torch.load(best_model_path, map_location=DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
log(f'Loaded best checkpoint from epoch {ckpt["epoch"]}')

test_loss, test_acc, test_f1, test_preds, test_true = evaluate(
    model, test_loader, DEVICE, 'TEST SET (original)')

log('\n' + '='*50)
log(f'RANDOMIZED MODEL — TEST RESULTS')
log('='*50)
log(f'  Test Accuracy: {test_acc*100:.2f}%')
log(f'  Test Macro-F1: {test_f1:.4f}')
log(f'  Test Loss:     {test_loss:.4f}')
log('='*50)

report_str = classification_report(test_true, test_preds, target_names=CLASSES)
log(report_str)

results_path = os.path.join(OUTPUT_DIR, f'test_results_{RUN_NAME}.txt')
with open(results_path, 'w') as f:
    f.write(f'Run:            {RUN_NAME}\n')
    f.write(f'Seed:           {SEED}\n')
    f.write(f'Model type:     randomized background\n')
    f.write(f'Test set:       original (same as Phase 2)\n')
    f.write(f'Test Accuracy:  {test_acc*100:.4f}%\n')
    f.write(f'Test Macro-F1:  {test_f1:.6f}\n')
    f.write(f'Test Loss:      {test_loss:.6f}\n\n')
    f.write(report_str)

metrics_path = os.path.join(OUTPUT_DIR, f'metrics_{RUN_NAME}.json')
with open(metrics_path, 'w') as f:
    json.dump({
        'run_name':     RUN_NAME,
        'seed':         SEED,
        'model_type':   'randomized',
        'test_acc':     test_acc,
        'test_f1':      test_f1,
        'test_loss':    test_loss,
        'best_val_acc': best_val_acc,
    }, f, indent=2)
log(f'Metrics saved: {metrics_path}')


# =============================================================================
# SECTION 10: TRAINING CURVES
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
plt.suptitle(f'Randomized Model Training History — {RUN_NAME}',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
curve_path = os.path.join(OUTPUT_DIR, f'figure5_training_curves_{RUN_NAME}.png')
plt.savefig(curve_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Training curves saved: {curve_path}')


# =============================================================================
# SECTION 11: CONFUSION MATRIX
# =============================================================================
section('CONFUSION MATRIX')

cm      = confusion_matrix(test_true, test_preds)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
fig, ax = plt.subplots(figsize=(18, 16))
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens',
            xticklabels=CLASSES, yticklabels=CLASSES,
            ax=ax, linewidths=0.3, annot_kws={'size': 7})
ax.set_xlabel('Predicted', fontsize=13, fontweight='bold')
ax.set_ylabel('True',      fontsize=13, fontweight='bold')
ax.set_title(f'Randomized Model — Normalized Confusion Matrix (Test Set)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, f'figure8_confusion_matrix_{RUN_NAME}.png')
plt.savefig(cm_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Confusion matrix saved: {cm_path}')


# =============================================================================
# SECTION 12: GRAD-CAM (built-in implementation)
# =============================================================================
section('GRAD-CAM VISUALIZATIONS')


def show_cam_on_image(img_float, cam_map, use_rgb=True):
    h, w = img_float.shape[:2]
    cam_resized = cv2.resize(cam_map, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    if use_rgb:
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = heatmap.astype(np.float32) / 255.0
    overlay = np.clip(0.5 * heatmap + 0.5 * img_float, 0, 1)
    return np.uint8(255 * overlay)


class GradCAM:
    def __init__(self, model, target_layers):
        self.model        = model
        self.target_layer = target_layers[0]
        self.activations  = None
        self.gradients    = None
        self.target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, 'activations', o.detach()))
        self.target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, 'gradients', go[0].detach()))

    def __call__(self, input_tensor, targets=None):
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)
        output = self.model(input_tensor)
        if targets is None:
            targets = output.argmax(dim=1)
        cam_maps = []
        for i in range(input_tensor.shape[0]):
            self.model.zero_grad()
            out   = self.model(input_tensor[i].unsqueeze(0))
            score = out[0, targets[i] if hasattr(targets, '__len__') else targets]
            score.backward(retain_graph=True)
            weights = self.gradients[0].mean(dim=(1, 2), keepdim=True)
            cam     = torch.relu((weights * self.activations[0]).sum(dim=0))
            cam_min, cam_max = cam.min(), cam.max()
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
            cam_maps.append(cam.cpu().numpy())
        return np.array(cam_maps)


cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

sample_pil, sample_tensors, sample_cls = [], [], []
for cls in [c for c in CLASSES if c != 'nothing'][:10]:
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
    axes[i,0].imshow(pil);     axes[i,0].set_title(f'Original: {cls}', fontsize=9); axes[i,0].axis('off')
    axes[i,1].imshow(overlay); axes[i,1].set_title('Grad-CAM', fontsize=9);         axes[i,1].axis('off')

plt.suptitle(f'Randomized Model Grad-CAM — {RUN_NAME}\nRed=High | Blue=Low',
             fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
gcam_path = os.path.join(OUTPUT_DIR, f'figure9_gradcam_{RUN_NAME}.png')
plt.savefig(gcam_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Grad-CAM saved: {gcam_path}')


# =============================================================================
# SECTION 13: BACKGROUND RELIANCE SCORE
# =============================================================================
section('BACKGROUND RELIANCE SCORE (BRS)')


def get_skin_mask_float(pil_img, size=224):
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
    mask = get_skin_mask_float(pil, size=cmap.shape[0])
    brs_scores.append(float((cmap * (1.0 - mask)).sum() / (cmap.sum() + 1e-8)))

brs_mean = float(np.mean(brs_scores))
brs_std  = float(np.std(brs_scores))

log(f'\n  Mean BRS: {brs_mean:.4f}  ({brs_mean*100:.1f}% attention outside hand)')
log(f'  Std  BRS: {brs_std:.4f}')

with open(os.path.join(OUTPUT_DIR, f'brs_{RUN_NAME}.txt'), 'w') as f:
    f.write(f'Mean BRS: {brs_mean:.6f}\n')
    f.write(f'Std  BRS: {brs_std:.6f}\n')
    f.write('n=500 (nothing excluded)\n')

with open(metrics_path) as f:
    metrics = json.load(f)
metrics['brs_mean'] = brs_mean
metrics['brs_std']  = brs_std
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(brs_scores, bins=40, color='seagreen', edgecolor='white', alpha=0.85)
ax.axvline(brs_mean, color='red', lw=2.5, ls='--', label=f'Mean={brs_mean:.3f}')
ax.axvline(brs_mean+brs_std, color='orange', lw=1.5, ls=':', label='Mean+/-1SD')
ax.axvline(brs_mean-brs_std, color='orange', lw=1.5, ls=':')
ax.set(xlabel='Background Reliance Score', ylabel='Count',
       title=f'BRS Distribution — Randomized Model ({RUN_NAME})')
ax.legend(); ax.grid(alpha=0.3)
ax.text(0.98, 0.95, f'Mean:{brs_mean:.3f}\nStd:{brs_std:.3f}\nn=500',
        transform=ax.transAxes, ha='right', va='top',
        bbox=dict(boxstyle='round', fc='lightyellow', alpha=0.8), fontsize=11)
plt.tight_layout()
brs_fig = os.path.join(OUTPUT_DIR, f'figure6_brs_{RUN_NAME}.png')
plt.savefig(brs_fig, dpi=150, bbox_inches='tight')
plt.close()
log(f'BRS histogram saved: {brs_fig}')


# =============================================================================
# SECTION 14: FINAL SUMMARY
# =============================================================================
section('SUMMARY')

summary = f"""
PHASE 3 RESULTS SUMMARY — {RUN_NAME}
{'='*55}
Model type:     ResNet-18 with background-randomized training
Seed:           {SEED}
SLURM Job ID:   {SLURM_JOB_ID}
Epochs:         {NUM_EPOCHS}
Background pool: MS-COCO val2017 ({len(coco_image_paths)} images)
Segmentation:   HSV skin-tone masking

SPLIT (fixed seed=42 — identical across all 20 runs)
  Train:         {len(train_paths):,} (randomized)
  Validation:    {len(val_paths):,}  (randomized)
  Test:          {len(test_paths):,}  (original, fixed split seed=42)

RESULTS
  Best Val Acc:   {best_val_acc*100:.2f}%
  Test Accuracy:  {test_acc*100:.2f}%
  Test Macro-F1:  {test_f1:.4f}
  BRS Mean:       {brs_mean:.4f}  ({brs_mean*100:.1f}% outside hand)
  BRS Std:        {brs_std:.4f}

OUTPUT FOLDER: {OUTPUT_DIR}/
  model_best_{RUN_NAME}.pth
  metrics_{RUN_NAME}.json
  test_results_{RUN_NAME}.txt
  figure4_background_randomization.png
  figure5_training_curves_{RUN_NAME}.png
  figure6_brs_{RUN_NAME}.png
  figure8_confusion_matrix_{RUN_NAME}.png
  figure9_gradcam_{RUN_NAME}.png

NEXT STEP: Run Phase 4 script to compare baseline vs randomized
"""

log(summary)
with open(os.path.join(OUTPUT_DIR, f'SUMMARY_{RUN_NAME}.txt'), 'w') as f:
    f.write(summary)

log('Phase 3 complete!')
