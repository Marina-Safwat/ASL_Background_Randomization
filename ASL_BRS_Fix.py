"""
=============================================================================
BRS Fix Script — Recomputes Background Reliance Score for all runs
Run this separately to get real BRS values for both baseline and randomized models.

HOW TO RUN:
  srun apptainer exec --nv /home/shared/sif/csci-2025-Fall.sif python3 ASL_BRS_Fix.py \
      --baseline_outputs   /home/mg2de/ASL_RS/outputs \
      --randomized_outputs /home/mg2de/ASL_RS/Randomized/outputs \
      --data_root /home/mg2de/asl/asl_baseline/data/asl_alphabet/asl_alphabet_train/asl_alphabet_train \
      --out_dir   /home/mg2de/ASL_RS/compare
=============================================================================
"""
import os, json, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import cv2
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--baseline_outputs',   type=str, required=True)
parser.add_argument('--randomized_outputs', type=str, required=True)
parser.add_argument('--data_root', type=str, required=True)
parser.add_argument('--out_dir',   type=str, required=True)
parser.add_argument('--n_samples', type=int, default=500)
parser.add_argument('--split_seed',type=int, default=42)
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

def log(msg): print(msg, flush=True)
def section(t): print(f'\n{"="*60}\n  {t}\n{"="*60}', flush=True)

# =============================================================================
# FIND TEST PATHS using fixed split seed
# =============================================================================
section('BUILDING TEST SET')

# Find classes
actual_root = args.data_root
for root, dirs, _ in os.walk(args.data_root):
    if any(d for d in dirs if len(d)==1 and d.isalpha()):
        actual_root = root
        break

CLASSES     = sorted([d for d in os.listdir(actual_root)
                      if os.path.isdir(os.path.join(actual_root, d))])
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NOTHING_IDX  = CLASS_TO_IDX.get('nothing', None)
log(f'Classes: {len(CLASSES)} | nothing index: {NOTHING_IDX}')

from sklearn.model_selection import train_test_split
all_paths, all_labels = [], []
for cls in CLASSES:
    for fname in os.listdir(os.path.join(actual_root, cls)):
        if fname.lower().endswith(('.jpg','.jpeg','.png')):
            all_paths.append(os.path.join(actual_root, cls, fname))
            all_labels.append(CLASS_TO_IDX[cls])

tvp, test_paths, tvl, test_labels = train_test_split(
    all_paths, all_labels, test_size=0.15,
    stratify=all_labels, random_state=args.split_seed)
log(f'Test set: {len(test_paths):,} images (split_seed={args.split_seed})')

# Filter out nothing class
valid_test = [(p, l) for p, l in zip(test_paths, test_labels) if l != NOTHING_IDX]
sample_idx = np.random.RandomState(42).choice(
    len(valid_test), min(args.n_samples, len(valid_test)), replace=False)
log(f'BRS samples: {len(sample_idx)} (nothing excluded)')


# =============================================================================
# GRAD-CAM IMPLEMENTATION
# =============================================================================
def show_cam_on_image(img_float, cam_map):
    h, w = img_float.shape[:2]
    cam_r = cv2.resize(cam_map, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
    heatmap  = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.uint8(255 * np.clip(0.5*heatmap + 0.5*img_float, 0, 1))

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients   = None
        target_layer.register_forward_hook(
            lambda m,i,o: setattr(self, 'activations', o.detach()))
        target_layer.register_full_backward_hook(
            lambda m,gi,go: setattr(self, 'gradients', go[0].detach()))

    def __call__(self, tensor):
        self.model.eval()
        tensor = tensor.requires_grad_(True)
        out    = self.model(tensor)
        self.model.zero_grad()
        out[0, out.argmax(1).item()].backward()
        weights = self.gradients[0].mean(dim=(1,2), keepdim=True)
        cam     = torch.relu((weights * self.activations[0]).sum(0))
        cmin, cmax = cam.min(), cam.max()
        cam = (cam - cmin) / (cmax - cmin + 1e-8)
        return cam.cpu().numpy()

def get_skin_mask(pil_img, size=224):
    arr  = np.array(pil_img.resize((size, size)))
    bgr  = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,
                       np.array([0,20,70], dtype=np.uint8),
                       np.array([20,255,255], dtype=np.uint8))
    k    = np.ones((7,7), np.uint8)
    mask = cv2.dilate(mask, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return (mask > 0).astype(np.float32)

def build_model(num_classes, checkpoint_path):
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    m.load_state_dict(ckpt['model_state_dict'])
    m = m.to(DEVICE)
    m.eval()
    return m

def compute_brs_for_checkpoint(ckpt_path, label):
    log(f'\nComputing BRS for: {label}')
    log(f'  Checkpoint: {ckpt_path}')
    model   = build_model(len(CLASSES), ckpt_path)
    gradcam = GradCAM(model, model.layer4[-1])
    scores  = []
    for i in tqdm(sample_idx, desc=f'  BRS {label}'):
        path, _ = valid_test[i]
        pil  = Image.open(path).convert('RGB')
        t    = eval_transform(pil).unsqueeze(0).to(DEVICE)
        cmap = gradcam(t)
        mask = get_skin_mask(pil, size=cmap.shape[0])
        scores.append(float((cmap*(1-mask)).sum() / (cmap.sum()+1e-8)))
    return float(np.mean(scores)), float(np.std(scores)), scores


# =============================================================================
# FIND ONE CHECKPOINT PER RUN FOLDER
# =============================================================================
def find_checkpoints(outputs_dir, prefix):
    ckpts = []
    for folder in sorted(os.listdir(outputs_dir)):
        if not folder.startswith(prefix):
            continue
        fpath = os.path.join(outputs_dir, folder)
        if not os.path.isdir(fpath):
            continue
        for fname in os.listdir(fpath):
            if fname.startswith('model_best_') and fname.endswith('.pth'):
                ckpts.append((folder, os.path.join(fpath, fname)))
                break
    return ckpts

baseline_ckpts   = find_checkpoints(args.baseline_outputs,   'baseline_job')
randomized_ckpts = find_checkpoints(args.randomized_outputs, 'randomized_job')
log(f'\nBaseline checkpoints found:   {len(baseline_ckpts)}')
log(f'Randomized checkpoints found: {len(randomized_ckpts)}')


# =============================================================================
# COMPUTE BRS FOR ALL RUNS
# =============================================================================
section('COMPUTING BRS — BASELINE RUNS')
bl_brs_means, bl_brs_stds = [], []
for folder, ckpt_path in baseline_ckpts:
    mean, std, _ = compute_brs_for_checkpoint(ckpt_path, folder)
    bl_brs_means.append(mean)
    bl_brs_stds.append(std)
    log(f'  {folder}: BRS = {mean:.4f} +/- {std:.4f}')

section('COMPUTING BRS — RANDOMIZED RUNS')
rn_brs_means, rn_brs_stds = [], []
for folder, ckpt_path in randomized_ckpts:
    mean, std, _ = compute_brs_for_checkpoint(ckpt_path, folder)
    rn_brs_means.append(mean)
    rn_brs_stds.append(std)
    log(f'  {folder}: BRS = {mean:.4f} +/- {std:.4f}')


# =============================================================================
# SUMMARY
# =============================================================================
section('BRS RESULTS')

bl_arr = np.array(bl_brs_means)
rn_arr = np.array(rn_brs_means)

log(f'\nBaseline   BRS: {bl_arr.mean():.4f} +/- {bl_arr.std():.4f}')
log(f'Randomized BRS: {rn_arr.mean():.4f} +/- {rn_arr.std():.4f}')

if len(bl_arr) == len(rn_arr) and len(bl_arr) > 1:
    from scipy import stats
    t, p = stats.ttest_rel(bl_arr, rn_arr)
    sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns'
    log(f'\nPaired t-test: t={t:.4f}, p={p:.6f} ({sig})')
    direction = 'Randomized has LOWER BRS (less background reliance)' \
                if rn_arr.mean() < bl_arr.mean() else \
                'Baseline has LOWER BRS'
    log(f'Direction: {direction}')
else:
    t, p = None, None

# Save results
brs_results = {
    'baseline_brs_per_run':   bl_brs_means,
    'randomized_brs_per_run': rn_brs_means,
    'baseline_brs_mean':   float(bl_arr.mean()) if len(bl_arr)>0 else None,
    'baseline_brs_std':    float(bl_arr.std())  if len(bl_arr)>0 else None,
    'randomized_brs_mean': float(rn_arr.mean()) if len(rn_arr)>0 else None,
    'randomized_brs_std':  float(rn_arr.std())  if len(rn_arr)>0 else None,
    'ttest_t': float(t) if t else None,
    'ttest_p': float(p) if p else None,
}
out_path = os.path.join(args.out_dir, 'brs_results.json')
with open(out_path, 'w') as f:
    json.dump(brs_results, f, indent=2)
log(f'\nBRS results saved to: {out_path}')
log('Share brs_results.json and we will add it to the paper.')
