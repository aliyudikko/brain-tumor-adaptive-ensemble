
## FILE: README.md

````markdown
# Brain Tumor Adaptive Attention-Guided Ensemble

PyTorch research code for **"An Adaptive Attention-Guided Ensemble of DenseNet201,
EfficientNetV2-S, and ConvNeXt-Tiny for Brain Tumor Classification"** (4-class MRI:
`glioma`, `meningioma`, `notumor`, `pituitary`).

> **Status:** this repository implements a *proposed methodology*. It contains **no reported
> results**. Any performance number must come from your own completed runs. The code makes
> **no claim of novelty** and **no claim of clinical validity**.

## 1. Research objective
Test whether a sample-dependent, attention-based weighting of three complementary CNN
representations improves 4-class brain tumor MRI classification over (a) each single
backbone, (b) uniform feature averaging and (c) feature concatenation, under an identical
data, preprocessing and evaluation pipeline.

## 2. Architecture
```
x (B,3,224,224)
 ├─ DenseNet201       → f_D → Linear→LN→GELU→Dropout → z_D (B,512)
 ├─ EfficientNetV2-S  → f_E → Linear→LN→GELU→Dropout → z_E (B,512)
 └─ ConvNeXt-Tiny     → f_C → Linear→LN→GELU→Dropout → z_C (B,512)
s_i = vᵀ tanh(W z_i + b)         scores (B,3)
α = softmax(s, dim=1)            attention_weights (B,3), Σα = 1
z_fused = α_D z_D + α_E z_E + α_C z_C   (B,512)
Linear(512→256) → GELU → Dropout → Linear(256→4)   logits (B,4)
```
Backbone feature sizes are read from `backbone.num_features` (never hardcoded). `W`, `b`, `v`
are shared across the three branches. The attention weights are **learned contribution weights
of the fusion mechanism**. They are not uncertainty, confidence or clinical reliability.

## 3. Repository structure
```
configs/config.yaml   src/{dataset,models,engine,metrics,gradcam}.py   train.py
requirements.txt      README.md      .gitignore      outputs/
```

## 4. Installation
```bash
git clone https://github.com/aliyudikko/brain-tumor-adaptive-ensemble.git
cd brain-tumor-adaptive-ensemble
pip install -r requirements.txt
```

## 5. Dataset preparation
Supported layouts (class folders must be exactly `glioma, meningioma, notumor, pituitary`):

1. `root/{Training,Testing}/<class>/` (validation is split from Training, stratified, fixed seed)
2. `root/{train,val,test}/<class>/`
3. `root/<class>/` (stratified train/val/test split; a leakage warning is printed)

Existing train/val/test separations are always preserved. Augmentation happens only after
splitting, and only on the training split. An exact-duplicate (MD5) audit runs across splits.
**Near-duplicate images (e.g. many slices from the same patient) cannot be detected
automatically. Prefer a patient-level split.**

## 6. Kaggle setup
Enable **GPU** and **Internet** (needed to download pretrained timm weights), add your dataset, then:
```bash
git clone https://github.com/YOUR_USERNAME/brain-tumor-adaptive-ensemble.git
cd brain-tumor-adaptive-ensemble
pip install -r requirements.txt
python train.py --data-dir /kaggle/input/YOUR_DATASET --mode adaptive
```

## 7. Training
```bash
python train.py --data-dir /kaggle/input/YOUR_DATASET --mode adaptive --epochs 30 --batch-size 32 --seed 42
python train.py --resume outputs/<exp_id>/checkpoints/last_model.pt --mode adaptive --data-dir /kaggle/input/YOUR_DATASET
```
CLI arguments override YAML. `--lr` sets the backbone LR and rescales fusion/head LRs to keep
the configured ratios. Differential LRs (backbone < fusion/head) are logged at start-up.

## 8. Ablation experiments
```bash
for MODE in adaptive concat average single_densenet single_efficientnet single_convnext; do
  for SEED in 42 43 44; do
    python train.py --data-dir /kaggle/input/YOUR_DATASET --mode $MODE --seed $SEED
  done
done
```
Single-backbone modes keep the same 512-D projection and classification head, so the only
difference from the ensembles is the number of branches.

## 9. Evaluation
Model selection uses **validation macro-F1** only. The test set is evaluated once, after
training, with the best-validation checkpoint. Reported: accuracy, macro/weighted
precision/recall/F1, OvR macro/weighted ROC-AUC, ECE (configurable bins), Brier score, NLL,
confusion matrix, and (adaptive mode) overall/per-class mean α.

## 10. Grad-CAM
Implemented directly (no extra dependency). For each backbone the target layer is discovered
automatically (last convolutional feature map before global pooling) and logged. CAMs are
computed w.r.t. the **ensemble** logit of the predicted class. Figures show the MRI, one heatmap per
branch, true/predicted class, and α_D, α_E, α_C.

## 11. Output files
```
outputs/<mode>_seed<seed>_<timestamp>/
├── config_used.yaml   run.log
├── checkpoints/{best_model.pt,last_model.pt}
├── metrics/{metrics.json,test_predictions.csv,classification_report.csv,history.csv,attention_per_class.csv}
├── plots/{confusion_matrix,roc_curve,attention_distribution,attention_per_class,training_curves}.png
└── gradcam/*.png
```

## 12. Reproducibility
Seeds are set for Python, NumPy, PyTorch, CUDA and DataLoader workers (`--seed`, default 42), and
deterministic cuDNN is enabled (`training.deterministic`, with `warn_only` for ops that lack a deterministic
implementation). Seed, versions, GPU, dataset counts, architecture, parameter counts and the full
configuration are logged and saved. Bit-exact reproduction across different hardware is not guaranteed.

## 13. Research limitations
- α values describe the fusion's learned weighting. They do not prove one CNN is "more correct" or "more reliable".
- Public MRI datasets may contain near-duplicates or patient overlap across splits, which inflates scores.
- Single-dataset results do not establish external validity. This is research code, not a medical device.
- Report mean ± std over multiple seeds and use statistical tests before claiming improvements.
````

---

## Installation
```bash
git clone https://github.com/YOUR_USERNAME/brain-tumor-adaptive-ensemble.git
cd brain-tumor-adaptive-ensemble
mkdir -p outputs/{checkpoints,metrics,plots,gradcam} && touch outputs/{checkpoints,metrics,plots,gradcam}/.gitkeep
pip install -r requirements.txt
```

## Kaggle execution
```bash
python train.py --data-dir /kaggle/input/YOUR_DATASET --mode adaptive
```

## Ablation execution
```bash
D=/kaggle/input/YOUR_DATASET
python train.py --data-dir $D --mode single_densenet
python train.py --data-dir $D --mode single_efficientnet
python train.py --data-dir $D --mode single_convnext
python train.py --data-dir $D --mode average
python train.py --data-dir $D --mode concat
python train.py --data-dir $D --mode adaptive
# multiple seeds
for S in 42 43 44; do python train.py --data-dir $D --mode adaptive --seed $S; done
```

## Expected output structure
```
outputs/
└── adaptive_seed42_YYYYMMDD_HHMMSS/
    ├── config_used.yaml
    ├── run.log
    ├── checkpoints/   best_model.pt  last_model.pt
    ├── metrics/       metrics.json  test_predictions.csv  classification_report.csv  history.csv  attention_per_class.csv
    ├── plots/         confusion_matrix.png  roc_curve.png  attention_distribution.png  attention_per_class.png  training_curves.png
    └── gradcam/       correct_idx*_*.png  misclassified_idx*_*.png
```

## Research validation checklist
- [ ] Dataset verified (audit and duplicate report in `run.log`)
- [ ] Four classes verified (enforced at load time)
- [ ] No leakage from test set (the test loader is used only after `fit()`)
- [ ] Individual CNN baselines trained
- [ ] Average fusion evaluated
- [ ] Concatenation fusion evaluated
- [ ] Adaptive attention evaluated
- [ ] Macro-F1 reported
- [ ] ROC-AUC reported
- [ ] ECE reported
- [ ] Attention weights saved (`test_predictions.csv`, `attention_per_class.csv`)
- [ ] Grad-CAM generated
- [ ] Multiple seeds evaluated
- [ ] Final test set used only after model selection

I have not executed this code in this chat, so no results are claimed. Run a 1-epoch smoke test first (`--epochs 1`) to confirm timm weights download and the layer discovery log lines look right for your timm version.