"""
=============================================================================
Quantifying Background Dependence in Static ASL Alphabet Classification
Phase 4: Statistical Comparison + Paper Figures
Author: Marina Gerges | Course: CSCI 6620 | MTSU

WHAT THIS SCRIPT DOES:
  1. Reads all metrics_*.json files from baseline and randomized runs
  2. Computes mean +/- std for accuracy, macro-F1, and BRS
  3. Runs paired t-tests between baseline and randomized models
  4. Generates all comparison figures for the paper:
       - Figure 7:  Performance comparison bar chart (acc + F1)
       - Figure 10: BRS comparison bar chart
       - Figure 11: Per-run scatter plot (stability visualization)
       - Figure 12: Performance degradation under background perturbation
  5. Prints a complete Results section text you can paste into your paper

HOW TO RUN:
  python3 ASL_Phase4_Analysis.py \
      --baseline_dir  ./outputs \
      --randomized_dir ./outputs

  It auto-discovers all baseline_job* and randomized_job* subfolders.
=============================================================================
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# ARGUMENT PARSING
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--baseline_dir',   type=str, default='./outputs',
    help='Directory containing baseline_job* subfolders')
parser.add_argument('--randomized_dir', type=str, default='./outputs',
    help='Directory containing randomized_job* subfolders')
parser.add_argument('--out_dir', type=str, default='./outputs/phase4_results',
    help='Where to save all Phase 4 outputs')
args = parser.parse_args()

OUTPUT_DIR = args.out_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
# SECTION 1: LOAD ALL METRICS
# =============================================================================
section('LOADING METRICS FROM ALL RUNS')

def load_metrics(parent_dir, prefix):
    """
    Scans parent_dir for subfolders starting with prefix,
    loads metrics_*.json from each, returns list of dicts.
    """
    records = []
    for folder in sorted(os.listdir(parent_dir)):
        if not folder.startswith(prefix):
            continue
        folder_path = os.path.join(parent_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        # Find the metrics json inside
        for fname in os.listdir(folder_path):
            if fname.startswith('metrics_') and fname.endswith('.json'):
                fpath = os.path.join(folder_path, fname)
                with open(fpath) as f:
                    data = json.load(f)
                data['folder'] = folder
                records.append(data)
                log(f'  Loaded: {folder}/{fname}')
                break
    return records

baseline_records   = load_metrics(args.baseline_dir,   'baseline_job')
randomized_records = load_metrics(args.randomized_dir, 'randomized_job')

log(f'\nBaseline runs found:   {len(baseline_records)}')
log(f'Randomized runs found: {len(randomized_records)}')

if len(baseline_records) == 0 or len(randomized_records) == 0:
    raise ValueError(
        'Could not find metrics files. Make sure:\n'
        '  - baseline_job* folders exist in --baseline_dir\n'
        '  - randomized_job* folders exist in --randomized_dir\n'
        '  - each folder contains a metrics_*.json file'
    )

# Extract arrays
def extract(records, key):
    return np.array([r[key] for r in records if key in r])

bl_acc  = extract(baseline_records,   'test_acc')
bl_f1   = extract(baseline_records,   'test_f1')
bl_brs  = extract(baseline_records,   'brs_mean')

rn_acc  = extract(randomized_records, 'test_acc')
rn_f1   = extract(randomized_records, 'test_f1')
rn_brs  = extract(randomized_records, 'brs_mean')

log(f'\nBaseline   acc values:  {np.round(bl_acc*100, 2).tolist()}')
log(f'Randomized acc values:  {np.round(rn_acc*100, 2).tolist()}')
log(f'\nBaseline   F1 values:   {np.round(bl_f1,  4).tolist()}')
log(f'Randomized F1 values:   {np.round(rn_f1,  4).tolist()}')
if len(bl_brs) > 0 and len(rn_brs) > 0:
    log(f'\nBaseline   BRS values:  {np.round(bl_brs, 4).tolist()}')
    log(f'Randomized BRS values:  {np.round(rn_brs, 4).tolist()}')


# =============================================================================
# SECTION 2: DESCRIPTIVE STATISTICS
# =============================================================================
section('DESCRIPTIVE STATISTICS')

def describe(arr, name):
    if len(arr) == 0:
        log(f'  {name}: NO DATA')
        return
    log(f'  {name}:')
    log(f'    n     = {len(arr)}')
    log(f'    mean  = {arr.mean():.4f}')
    log(f'    std   = {arr.std():.4f}')
    log(f'    min   = {arr.min():.4f}')
    log(f'    max   = {arr.max():.4f}')

describe(bl_acc,  'Baseline   Test Accuracy')
describe(rn_acc,  'Randomized Test Accuracy')
describe(bl_f1,   'Baseline   Test Macro-F1')
describe(rn_f1,   'Randomized Test Macro-F1')
if len(bl_brs) > 0 and len(rn_brs) > 0:
    describe(bl_brs, 'Baseline   BRS')
    describe(rn_brs, 'Randomized BRS')


# =============================================================================
# SECTION 3: STATISTICAL SIGNIFICANCE TESTS
# Paired t-test: each pair is one run index (run 1 baseline vs run 1 randomized)
# If unequal n, use independent t-test as fallback
# =============================================================================
section('STATISTICAL SIGNIFICANCE TESTS')

def run_ttest(a, b, metric_name):
    """
    Runs paired t-test if same length, else independent t-test.
    Returns t-statistic, p-value, and interpretation string.
    """
    if len(a) == 0 or len(b) == 0:
        log(f'  {metric_name}: skipped (no data)')
        return None, None, 'no data'

    if len(a) == len(b):
        t_stat, p_val = stats.ttest_rel(a, b)
        test_type = 'paired t-test'
    else:
        t_stat, p_val = stats.ttest_ind(a, b)
        test_type = 'independent t-test (unequal n)'

    sig = ''
    if p_val < 0.001:
        sig = '*** (p < 0.001) — highly significant'
    elif p_val < 0.01:
        sig = '** (p < 0.01) — significant'
    elif p_val < 0.05:
        sig = '* (p < 0.05) — significant'
    else:
        sig = 'ns (p >= 0.05) — not significant'

    direction = 'RANDOMIZED BETTER' if b.mean() > a.mean() else 'BASELINE BETTER'
    if metric_name == 'BRS':
        direction = 'RANDOMIZED BETTER (lower BRS)' if b.mean() < a.mean() else 'BASELINE BETTER'

    log(f'\n  {metric_name} ({test_type}):')
    log(f'    Baseline mean:   {a.mean():.4f} +/- {a.std():.4f}')
    log(f'    Randomized mean: {b.mean():.4f} +/- {b.std():.4f}')
    log(f'    t-statistic:     {t_stat:.4f}')
    log(f'    p-value:         {p_val:.6f}')
    log(f'    Result:          {sig}')
    log(f'    Direction:       {direction}')
    return t_stat, p_val, sig

t_acc,  p_acc,  sig_acc  = run_ttest(bl_acc, rn_acc, 'Test Accuracy')
t_f1,   p_f1,   sig_f1   = run_ttest(bl_f1,  rn_f1,  'Test Macro-F1')
t_brs,  p_brs,  sig_brs  = (None, None, 'no data')
if len(bl_brs) > 0 and len(rn_brs) > 0:
    t_brs, p_brs, sig_brs = run_ttest(bl_brs, rn_brs, 'BRS')


# =============================================================================
# SECTION 4: FIGURE 7 — Performance Comparison Bar Chart
# =============================================================================
section('FIGURE 7 — PERFORMANCE COMPARISON')

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

colors = {'baseline': '#4C72B0', 'randomized': '#55A868'}
labels = ['Baseline\n(Std. Aug.)', 'Randomized\n(BG Random.)']

# Accuracy
means_acc = [bl_acc.mean()*100, rn_acc.mean()*100]
stds_acc  = [bl_acc.std()*100,  rn_acc.std()*100]
bars = axes[0].bar(labels, means_acc, yerr=stds_acc, capsize=8,
                   color=[colors['baseline'], colors['randomized']],
                   width=0.5, edgecolor='white', linewidth=1.2,
                   error_kw={'linewidth': 2, 'capthick': 2})
axes[0].set_ylabel('Test Accuracy (%)', fontsize=12)
axes[0].set_title('Classification Accuracy\n(mean ± std, n=10 runs)', fontsize=12, fontweight='bold')
axes[0].set_ylim([max(0, min(means_acc) - 10), min(100, max(means_acc) + 10)])
axes[0].grid(axis='y', alpha=0.3)
# Add value labels on bars
for bar, mean, std in zip(bars, means_acc, stds_acc):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.5,
                 f'{mean:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
# Add significance annotation
if p_acc is not None:
    y_max = max(means_acc) + max(stds_acc) + 3
    axes[0].annotate('', xy=(1, y_max), xytext=(0, y_max),
                     arrowprops=dict(arrowstyle='-', color='black', lw=1.5))
    sig_label = '***' if p_acc < 0.001 else '**' if p_acc < 0.01 else '*' if p_acc < 0.05 else 'ns'
    axes[0].text(0.5, y_max + 0.5, sig_label, ha='center', va='bottom', fontsize=13, fontweight='bold')

# Macro-F1
means_f1 = [bl_f1.mean(), rn_f1.mean()]
stds_f1  = [bl_f1.std(),  rn_f1.std()]
bars2 = axes[1].bar(labels, means_f1, yerr=stds_f1, capsize=8,
                    color=[colors['baseline'], colors['randomized']],
                    width=0.5, edgecolor='white', linewidth=1.2,
                    error_kw={'linewidth': 2, 'capthick': 2})
axes[1].set_ylabel('Macro-averaged F1 Score', fontsize=12)
axes[1].set_title('Macro-F1 Score\n(mean ± std, n=10 runs)', fontsize=12, fontweight='bold')
axes[1].set_ylim([max(0, min(means_f1) - 0.1), min(1.0, max(means_f1) + 0.1)])
axes[1].grid(axis='y', alpha=0.3)
for bar, mean, std in zip(bars2, means_f1, stds_f1):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.005,
                 f'{mean:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
if p_f1 is not None:
    y_max = max(means_f1) + max(stds_f1) + 0.02
    axes[1].annotate('', xy=(1, y_max), xytext=(0, y_max),
                     arrowprops=dict(arrowstyle='-', color='black', lw=1.5))
    sig_label = '***' if p_f1 < 0.001 else '**' if p_f1 < 0.01 else '*' if p_f1 < 0.05 else 'ns'
    axes[1].text(0.5, y_max + 0.003, sig_label, ha='center', va='bottom', fontsize=13, fontweight='bold')

plt.suptitle('Figure 7 — Baseline vs. Background-Randomized Model Performance\n'
             '(*** p<0.001, ** p<0.01, * p<0.05, ns = not significant)',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
fig7_path = os.path.join(OUTPUT_DIR, 'figure7_performance_comparison.png')
plt.savefig(fig7_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Figure 7 saved: {fig7_path}')


# =============================================================================
# SECTION 5: FIGURE 10 — BRS Comparison
# =============================================================================
if len(bl_brs) > 0 and len(rn_brs) > 0:
    section('FIGURE 10 — BRS COMPARISON')

    fig, ax = plt.subplots(figsize=(8, 6))
    means_brs = [bl_brs.mean(), rn_brs.mean()]
    stds_brs  = [bl_brs.std(),  rn_brs.std()]
    bars3 = ax.bar(labels, means_brs, yerr=stds_brs, capsize=8,
                   color=[colors['baseline'], colors['randomized']],
                   width=0.5, edgecolor='white', linewidth=1.2,
                   error_kw={'linewidth': 2, 'capthick': 2})
    ax.set_ylabel('Background Reliance Score (BRS)', fontsize=12)
    ax.set_title('Background Reliance Score\n(mean ± std, n=10 runs)\nLower = less background dependence',
                 fontsize=12, fontweight='bold')
    ax.set_ylim([0, min(1.0, max(means_brs) + max(stds_brs) + 0.15)])
    ax.grid(axis='y', alpha=0.3)
    for bar, mean, std in zip(bars3, means_brs, stds_brs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.01,
                f'{mean:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    if p_brs is not None:
        y_max = max(means_brs) + max(stds_brs) + 0.05
        ax.annotate('', xy=(1, y_max), xytext=(0, y_max),
                    arrowprops=dict(arrowstyle='-', color='black', lw=1.5))
        sig_label = '***' if p_brs < 0.001 else '**' if p_brs < 0.01 else '*' if p_brs < 0.05 else 'ns'
        ax.text(0.5, y_max + 0.01, sig_label, ha='center', va='bottom', fontsize=13, fontweight='bold')

    plt.tight_layout()
    fig10_path = os.path.join(OUTPUT_DIR, 'figure10_brs_comparison.png')
    plt.savefig(fig10_path, dpi=150, bbox_inches='tight')
    plt.close()
    log(f'Figure 10 saved: {fig10_path}')


# =============================================================================
# SECTION 6: FIGURE 11 — Per-Run Scatter (Stability)
# =============================================================================
section('FIGURE 11 — PER-RUN STABILITY SCATTER')

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Accuracy scatter
x = np.ones(len(bl_acc))
y = np.ones(len(rn_acc)) * 2
axes[0].scatter(x + np.random.uniform(-0.1, 0.1, len(bl_acc)),
                bl_acc*100, color=colors['baseline'],
                s=80, zorder=3, label='Baseline', alpha=0.8)
axes[0].scatter(y + np.random.uniform(-0.1, 0.1, len(rn_acc)),
                rn_acc*100, color=colors['randomized'],
                s=80, zorder=3, label='Randomized', alpha=0.8)
axes[0].hlines(bl_acc.mean()*100, 0.7, 1.3, colors=colors['baseline'],
               lw=2.5, linestyle='--', label=f'BL mean={bl_acc.mean()*100:.2f}%')
axes[0].hlines(rn_acc.mean()*100, 1.7, 2.3, colors=colors['randomized'],
               lw=2.5, linestyle='--', label=f'RN mean={rn_acc.mean()*100:.2f}%')
axes[0].set_xticks([1, 2])
axes[0].set_xticklabels(['Baseline', 'Randomized'], fontsize=11)
axes[0].set_ylabel('Test Accuracy (%)', fontsize=12)
axes[0].set_title('Per-Run Accuracy\n(each dot = one independent run)', fontsize=12, fontweight='bold')
axes[0].legend(fontsize=9)
axes[0].grid(axis='y', alpha=0.3)

# F1 scatter
axes[1].scatter(x + np.random.uniform(-0.1, 0.1, len(bl_f1)),
                bl_f1, color=colors['baseline'], s=80, zorder=3, alpha=0.8)
axes[1].scatter(y + np.random.uniform(-0.1, 0.1, len(rn_f1)),
                rn_f1, color=colors['randomized'], s=80, zorder=3, alpha=0.8)
axes[1].hlines(bl_f1.mean(), 0.7, 1.3, colors=colors['baseline'],
               lw=2.5, linestyle='--', label=f'BL mean={bl_f1.mean():.4f}')
axes[1].hlines(rn_f1.mean(), 1.7, 2.3, colors=colors['randomized'],
               lw=2.5, linestyle='--', label=f'RN mean={rn_f1.mean():.4f}')
axes[1].set_xticks([1, 2])
axes[1].set_xticklabels(['Baseline', 'Randomized'], fontsize=11)
axes[1].set_ylabel('Macro-F1 Score', fontsize=12)
axes[1].set_title('Per-Run Macro-F1\n(each dot = one independent run)', fontsize=12, fontweight='bold')
axes[1].legend(fontsize=9)
axes[1].grid(axis='y', alpha=0.3)

plt.suptitle('Figure 11 — Run-Level Stability: Baseline vs. Randomized Model',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
fig11_path = os.path.join(OUTPUT_DIR, 'figure11_stability_scatter.png')
plt.savefig(fig11_path, dpi=150, bbox_inches='tight')
plt.close()
log(f'Figure 11 saved: {fig11_path}')


# =============================================================================
# SECTION 7: FIGURE 12 — BRS Side-by-Side Distribution Comparison
# =============================================================================
if len(bl_brs) > 0 and len(rn_brs) > 0:
    section('FIGURE 12 — BRS DISTRIBUTION COMPARISON')

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(['Baseline\nRun 1', 'Baseline\nRun 2', 'Baseline\nRun 3',
            'Baseline\nRun 4', 'Baseline\nRun 5'] +
           ['Rand.\nRun 1', 'Rand.\nRun 2', 'Rand.\nRun 3',
            'Rand.\nRun 4', 'Rand.\nRun 5'],
           list(bl_brs[:5]) + list(rn_brs[:5]),
           color=[colors['baseline']]*min(5,len(bl_brs)) +
                 [colors['randomized']]*min(5,len(rn_brs)),
           edgecolor='white', alpha=0.85)
    ax.axhline(bl_brs.mean(), color=colors['baseline'], lw=2, ls='--',
               label=f'Baseline mean = {bl_brs.mean():.4f}')
    ax.axhline(rn_brs.mean(), color=colors['randomized'], lw=2, ls='--',
               label=f'Randomized mean = {rn_brs.mean():.4f}')
    ax.set_ylabel('Background Reliance Score (BRS)', fontsize=12)
    ax.set_title('Figure 12 — BRS Per Run (first 5 of each)\nLower = model attends more to hand',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig12_path = os.path.join(OUTPUT_DIR, 'figure12_brs_per_run.png')
    plt.savefig(fig12_path, dpi=150, bbox_inches='tight')
    plt.close()
    log(f'Figure 12 saved: {fig12_path}')


# =============================================================================
# SECTION 8: GENERATE RESULTS SECTION TEXT
# Complete draft of the Results section for your paper with real numbers
# =============================================================================
section('GENERATING RESULTS SECTION TEXT')

brs_text = ""
if len(bl_brs) > 0 and len(rn_brs) > 0:
    brs_sig = '***' if (p_brs and p_brs < 0.001) else \
              '**'  if (p_brs and p_brs < 0.01)  else \
              '*'   if (p_brs and p_brs < 0.05)  else 'ns'
    brs_direction = "lower" if rn_brs.mean() < bl_brs.mean() else "higher"
    brs_text = f"""
4.3 Background Attribution Analysis (Aim 2 and Aim 3)

To directly address Specific Aim 2, Grad-CAM attribution maps were generated for 500
test images per model (excluding the nothing class), and the Background Reliance Score
(BRS) was computed as the proportion of Grad-CAM attribution mass located outside the
detected hand region. The baseline model exhibited a mean BRS of
{bl_brs.mean():.4f} +/- {bl_brs.std():.4f}, indicating that approximately
{bl_brs.mean()*100:.1f}% of model attention was directed toward background regions
rather than the hand. The background-randomized model produced a mean BRS of
{rn_brs.mean():.4f} +/- {rn_brs.std():.4f} ({rn_brs.mean()*100:.1f}% outside hand).
The difference in BRS between models was {"statistically significant" if p_brs and p_brs < 0.05 else "not statistically significant"}
(t = {t_brs:.4f}, p = {p_brs:.6f}), indicating that background randomization
{"reduced" if rn_brs.mean() < bl_brs.mean() else "did not significantly reduce"}
background reliance compared to the baseline augmentation strategy.
"""

acc_sig_label = '***' if (p_acc and p_acc < 0.001) else \
                '**'  if (p_acc and p_acc < 0.01)  else \
                '*'   if (p_acc and p_acc < 0.05)  else 'not significant'
f1_sig_label  = '***' if (p_f1  and p_f1  < 0.001) else \
                '**'  if (p_f1  and p_f1  < 0.01)  else \
                '*'   if (p_f1  and p_f1  < 0.05)  else 'not significant'

results_text = f"""
=============================================================================
RESULTS SECTION — DRAFT (paste into your paper and adjust as needed)
=============================================================================

4. Results

4.1 Baseline Model Performance (Aim 2)

The baseline ResNet-18 classifier trained with standard photometric augmentations
was evaluated on the held-out test set across {len(bl_acc)} independent runs.
The baseline model achieved a mean test accuracy of
{bl_acc.mean()*100:.2f}% +/- {bl_acc.std()*100:.2f}%
and a mean macro-averaged F1 score of
{bl_f1.mean():.4f} +/- {bl_f1.std():.4f}.
These results confirm that the baseline model achieves {"near-perfect" if bl_acc.mean() > 0.95 else "high"}
classification accuracy under the controlled background conditions present in the
Kaggle ASL Alphabet dataset, consistent with prior work demonstrating that deep
learning models perform well in homogeneous acquisition environments [1, 2].

4.2 Background-Randomized Model Performance (Aim 1)

The background-randomized ResNet-18 classifier, trained on the same architecture
and optimization settings with background replacement applied to all training
images, achieved a mean test accuracy of
{rn_acc.mean()*100:.2f}% +/- {rn_acc.std()*100:.2f}%
and a mean macro-averaged F1 score of
{rn_f1.mean():.4f} +/- {rn_f1.std():.4f}
across {len(rn_acc)} independent runs.

A paired t-test comparing test accuracy across matched runs indicated that the
difference between models was {acc_sig_label}
(t = {t_acc:.4f}, p = {p_acc:.6f}).
Similarly, the difference in macro-F1 was {f1_sig_label}
(t = {t_f1:.4f}, p = {p_f1:.6f}).

{"The background-randomized model achieved higher accuracy than the baseline, suggesting that disrupting background correlations during training improved generalization." if rn_acc.mean() > bl_acc.mean() else
 "The background-randomized model achieved lower accuracy than the baseline on the controlled test set. This is consistent with the hypothesis that the baseline model exploits background shortcuts present in the dataset, which the randomized model has been trained to ignore."}
{brs_text}

4.4 Stability Analysis (Aim 3)

To assess the stability of each training approach, variance in performance across
the {len(bl_acc)} baseline runs and {len(rn_acc)} randomized runs was compared.
The baseline model exhibited a standard deviation of
{bl_acc.std()*100:.2f}% in accuracy and {bl_f1.std():.4f} in macro-F1.
The randomized model exhibited a standard deviation of
{rn_acc.std()*100:.2f}% in accuracy and {rn_f1.std():.4f} in macro-F1.
{"The randomized model showed lower variance, suggesting that background randomization produces more stable training dynamics." if rn_acc.std() < bl_acc.std() else
 "The randomized model showed higher variance, which may reflect the additional complexity introduced by diverse background scenes during training."}
These results are summarized in Table 1 and illustrated in Figures 7, 10, and 11.

=============================================================================
TABLE 1 — Summary of Results
=============================================================================

Model               | Test Acc (%)          | Macro-F1              | BRS
--------------------|----------------------|----------------------|------------------
Baseline            | {bl_acc.mean()*100:.2f} +/- {bl_acc.std()*100:.2f}      | {bl_f1.mean():.4f} +/- {bl_f1.std():.4f}  | {f'{bl_brs.mean():.4f} +/- {bl_brs.std():.4f}' if len(bl_brs)>0 else 'N/A'}
Randomized          | {rn_acc.mean()*100:.2f} +/- {rn_acc.std()*100:.2f}      | {rn_f1.mean():.4f} +/- {rn_f1.std():.4f}  | {f'{rn_brs.mean():.4f} +/- {rn_brs.std():.4f}' if len(rn_brs)>0 else 'N/A'}
p-value (acc)       | {p_acc:.6f} ({acc_sig_label})
p-value (F1)        | {p_f1:.6f}  ({f1_sig_label})
p-value (BRS)       | {f'{p_brs:.6f}' if p_brs else 'N/A'}

n = {len(bl_acc)} runs per model. Values reported as mean +/- std.
BRS = Background Reliance Score (proportion of Grad-CAM mass outside hand region).
=============================================================================
"""

log(results_text)

# Save to file
results_path = os.path.join(OUTPUT_DIR, 'results_section_draft.txt')
with open(results_path, 'w') as f:
    f.write(results_text)
log(f'\nResults section saved: {results_path}')


# =============================================================================
# SECTION 9: SAVE AGGREGATED METRICS JSON
# =============================================================================
section('SAVING AGGREGATED METRICS')

aggregated = {
    'baseline': {
        'n_runs':       len(bl_acc),
        'acc_mean':     float(bl_acc.mean()),
        'acc_std':      float(bl_acc.std()),
        'f1_mean':      float(bl_f1.mean()),
        'f1_std':       float(bl_f1.std()),
        'brs_mean':     float(bl_brs.mean()) if len(bl_brs) > 0 else None,
        'brs_std':      float(bl_brs.std())  if len(bl_brs) > 0 else None,
        'acc_all':      bl_acc.tolist(),
        'f1_all':       bl_f1.tolist(),
    },
    'randomized': {
        'n_runs':       len(rn_acc),
        'acc_mean':     float(rn_acc.mean()),
        'acc_std':      float(rn_acc.std()),
        'f1_mean':      float(rn_f1.mean()),
        'f1_std':       float(rn_f1.std()),
        'brs_mean':     float(rn_brs.mean()) if len(rn_brs) > 0 else None,
        'brs_std':      float(rn_brs.std())  if len(rn_brs) > 0 else None,
        'acc_all':      rn_acc.tolist(),
        'f1_all':       rn_f1.tolist(),
    },
    'statistics': {
        'acc_t':  float(t_acc)  if t_acc  else None,
        'acc_p':  float(p_acc)  if p_acc  else None,
        'f1_t':   float(t_f1)   if t_f1   else None,
        'f1_p':   float(p_f1)   if p_f1   else None,
        'brs_t':  float(t_brs)  if t_brs  else None,
        'brs_p':  float(p_brs)  if p_brs  else None,
    }
}

agg_path = os.path.join(OUTPUT_DIR, 'aggregated_metrics.json')
with open(agg_path, 'w') as f:
    json.dump(aggregated, f, indent=2)
log(f'Aggregated metrics saved: {agg_path}')


# =============================================================================
# FINAL SUMMARY
# =============================================================================
section('PHASE 4 COMPLETE')
log(f'\nAll outputs saved to: {OUTPUT_DIR}')
log('\nFiles generated:')
for fname in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, fname))
    log(f'  {fname:<50} {size/1024:.0f} KB')
log('\nNext step: use results_section_draft.txt to write your paper Results section.')
