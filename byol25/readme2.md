# BYOL Training - Improved Version

Implementasi BYOL (Bootstrap Your Own Latent) yang telah ditingkatkan dengan fokus pada:
- **Augmentasi yang lebih efisien** dengan sensitivity analysis
- **Arsitektur ringan** (ResNet-18, MobileNetV2) untuk resource terbatas
- **Optimasi hyperparameter** (EMA rate τ, projector/predictor design)
- **Training lebih cepat** dengan epoch lebih sedikit

## 🚀 Improvement yang Diimplementasikan

### 1. **Augmentasi Fleksibel**
- 3 tingkat augmentasi: `light`, `medium`, `strong`
- Mengurangi beban komputasi dengan augmentasi ringan
- Sensitivity analysis untuk menemukan augmentasi optimal

```python
--aug_strength light    # Minimal augmentation (paling cepat)
--aug_strength medium   # Balanced (default)
--aug_strength strong   # Aggressive (seperti BYOL original)
```

### 2. **Backbone Ringan**
- **ResNet-18**: ~11M parameters (vs ResNet-50: ~25M)
- **MobileNetV2**: ~3.5M parameters (paling ringan)
- Cocok untuk dataset kecil dan resource terbatas

```python
--backbone resnet18      # Recommended untuk CIFAR-10
--backbone mobilenet_v2  # Untuk resource sangat terbatas
```

### 3. **Optimasi EMA Decay (τ)**
- Configurable momentum untuk target network
- Eksperimen dengan nilai 0.99, 0.996, 0.999
- Impact signifikan pada kualitas representasi

```python
--tau 0.99   # Update lebih cepat
--tau 0.996  # Balanced (default)
--tau 0.999  # Update lebih smooth
```

### 4. **Projector/Predictor Arsitektur**
- Depth dan width yang dapat dikonfigurasi
- Mengurangi complexity tanpa mengorbankan performance

```python
--projector_layers 2 --predictor_layers 2  # Default
--projector_layers 1 --predictor_layers 1  # Lebih ringan
--projector_layers 3 --predictor_layers 2  # Lebih complex
```

### 5. **Training Efisien**
- Cosine annealing learning rate scheduler
- Early stopping dengan best checkpoint tracking
- Gradient clipping untuk stabilitas
- Epoch lebih sedikit (30-50 vs 100-200)

## 📦 Installation

```bash
# Install dependencies
pip install torch torchvision
pip install tensorboard tqdm pandas matplotlib

# Clone atau download file
# Pastikan file-file berikut ada:
# - byol_train_improved.py
# - linear_eval_improved.py
# - run_experiments.py
```

## 🎯 Quick Start

### Training Dasar
```bash
# Training dengan ResNet-18, augmentasi medium, 50 epoch
python byol_train_improved.py \
    --backbone resnet18 \
    --aug_strength medium \
    --epochs 50 \
    --batch_size 256 \
    --tau 0.996
```

### Training untuk Resource Terbatas
```bash
# MobileNetV2 + augmentasi ringan + epoch lebih sedikit
python byol_train_improved.py \
    --backbone mobilenet_v2 \
    --aug_strength light \
    --epochs 30 \
    --batch_size 128 \
    --tau 0.99
```

### Linear Evaluation
```bash
# Evaluate single checkpoint
python linear_eval_improved.py \
    --checkpoint ./checkpoints_improved/byol_best.pth \
    --backbone resnet18 \
    --epochs 20

# Evaluate semua checkpoints dalam folder
python linear_eval_improved.py \
    --checkpoints_dir ./checkpoints_improved \
    --backbone resnet18 \
    --epochs 20
```

## 🔬 Running Experiments

**Note**: Semua experiments akan otomatis log ke `log.txt` untuk tracking dan debugging.

### Experiment 1: Augmentation Sensitivity
```bash
python run_experiments.py \
    --experiment augmentation \
    --epochs 30 \
    --log_file log.txt
```
Output: Perbandingan accuracy dengan augmentasi light vs medium vs strong

### Experiment 2: EMA Decay Rate (τ)
```bash
python run_experiments.py \
    --experiment tau \
    --epochs 30
```
Output: Impact dari different momentum values (0.99, 0.996, 0.999)

### Experiment 3: Architecture Variations
```bash
python run_experiments.py \
    --experiment architecture \
    --epochs 30
```
Output: Performance dengan projector/predictor depth berbeda

### Experiment 4: Backbone Comparison
```bash
python run_experiments.py \
    --experiment backbone \
    --epochs 50
```
Output: ResNet-18 vs MobileNetV2

### Run All Experiments
```bash
python run_experiments.py \
    --experiment all \
    --epochs 30
```

## 📊 Monitoring Training

### TensorBoard
```bash
# Start TensorBoard
tensorboard --logdir runs

# Buka browser: http://localhost:6006
```

Metrics yang di-track:
- Training loss (per batch dan per epoch)
- Learning rate
- Model checkpoints

### Log Files
Semua experiments juga log ke `log.txt` dengan timestamped entries:

```bash
# View logs in real-time
tail -f log.txt

# View specific log level
python view_logs.py --log log.txt --level ERROR

# Generate summary
python view_logs.py --log log.txt --summary
```

## 🎛️ Parameter Reference

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 50 | Jumlah training epochs |
| `--batch_size` | 256 | Batch size |
| `--lr` | 3e-4 | Learning rate |
| `--weight_decay` | 1e-6 | Weight decay |

### Architecture Parameters

| Parameter | Default | Options |
|-----------|---------|---------|
| `--backbone` | resnet18 | resnet18, resnet50, mobilenet_v2 |
| `--projector_layers` | 2 | 1, 2, 3 |
| `--predictor_layers` | 2 | 1, 2, 3 |
| `--projection_size` | 256 | Any positive int |
| `--projection_hidden` | 2048 | Any positive int |
| `--predictor_hidden` | 512 | Any positive int |

### BYOL Hyperparameters

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `--tau` | 0.996 | 0.99-0.999 | EMA decay rate |
| `--aug_strength` | medium | light, medium, strong | Augmentation intensity |

### System Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--data` | ./data | Dataset directory |
| `--out_dir` | ./checkpoints_improved | Output directory |
| `--exp_name` | byol_improved | Experiment name |
| `--device` | cuda/cpu | Device to use |
| `--num_workers` | 4 | DataLoader workers |

## 📈 Expected Results

### CIFAR-10 Linear Evaluation Accuracy

| Configuration | Params | Epochs | Expected Acc |
|--------------|--------|--------|--------------|
| ResNet-18 + Medium Aug | 11M | 50 | 85-88% |
| ResNet-18 + Light Aug | 11M | 30 | 82-85% |
| MobileNetV2 + Medium Aug | 3.5M | 50 | 80-83% |
| MobileNetV2 + Light Aug | 3.5M | 30 | 77-80% |

*Note: Results dapat bervariasi tergantung hardware dan random seed*

## 💡 Best Practices

### Untuk Dataset Kecil (< 10K images)
```bash
python byol_train_improved.py \
    --backbone resnet18 \
    --aug_strength light \
    --epochs 30 \
    --tau 0.99 \
    --batch_size 128
```

### Untuk Resource Terbatas (< 4GB GPU)
```bash
python byol_train_improved.py \
    --backbone mobilenet_v2 \
    --aug_strength light \
    --epochs 30 \
    --batch_size 64 \
    --projector_layers 1 \
    --predictor_layers 1
```

### Untuk Maximum Performance
```bash
python byol_train_improved.py \
    --backbone resnet18 \
    --aug_strength strong \
    --epochs 100 \
    --tau 0.999 \
    --batch_size 512 \
    --projector_layers 3 \
    --predictor_layers 2
```

## 🔍 Troubleshooting

### Out of Memory
- Kurangi `--batch_size` (128 → 64)
- Gunakan `--backbone mobilenet_v2`
- Reduce `--projector_layers` dan `--predictor_layers`

### Training Tidak Konvergen
- Increase `--epochs`
- Try different `--tau` values
- Check `--aug_strength` (too strong dapat harmful)

### Low Accuracy
- Pastikan checkpoint loaded dengan benar
- Try `--aug_strength medium` atau `strong`
- Increase `--epochs` untuk training
- Increase linear eval `--epochs`

## 📊 Logging & Monitoring

### Viewing Logs

Semua experiments otomatis log ke `log.txt`. Gunakan `view_logs.py` untuk analisis:

```bash
# View entire log with colors
python view_logs.py --log log.txt

# View only errors
python view_logs.py --log log.txt --level ERROR

# View recent entries (last 50 lines)
python view_logs.py --log log.txt --tail 50

# Search for specific text
python view_logs.py --log log.txt --search "accuracy"

# Generate summary report
python view_logs.py --log log.txt --summary

# Show accuracy progression
python view_logs.py --log log.txt --accuracies
```

### Log Format

Logs menggunakan format standar:
```
[2025-12-07 10:30:45] [INFO] BYOLExperiments initialized
[2025-12-07 10:31:12] [SUCCESS] Experiment aug_light completed successfully in 245.3s
[2025-12-07 10:35:20] [RESULT] Augmentation 'light' achieved 84.32% accuracy
[2025-12-07 10:40:15] [ERROR] Error running experiment tau_0.99
```

**Log Levels:**
- `INFO`: General information
- `SUCCESS`: Successful operations
- `RESULT`: Experiment results (accuracies)
- `WARNING`: Non-critical issues
- `ERROR`: Errors and failures

## 📝 File Structure

```
.
├── byol_train_improved.py      # Main training script
├── linear_eval_improved.py     # Linear evaluation script
├── run_experiments.py          # Automated experiments (with logging)
├── view_logs.py                # Log viewer and analyzer
├── analyze_results.py          # Results visualization
├── README.md                   # This file
├── log.txt                     # Experiment logs (auto-generated)
├── data/                       # CIFAR-10 dataset (auto-downloaded)
├── checkpoints_improved/       # Model checkpoints
├── experiments/                # Experiment results
└── runs/                       # TensorBoard logs
```

## 🎓 Key Improvements Summary

1. **3-5x faster training** dengan epoch reduction (50 vs 200)
2. **60-70% less parameters** dengan ResNet-18 atau MobileNetV2
3. **Flexible augmentation** untuk different dataset characteristics
4. **Tunable hyperparameters** (τ, projector/predictor depth)
5. **Automated experiments** untuk systematic analysis
6. **Better monitoring** dengan TensorBoard integration

## 📚 References

- BYOL Paper: [Bootstrap Your Own Latent](https://arxiv.org/abs/2006.07733)
- Original Implementation: [byol-pytorch](https://github.com/lucidrains/byol-pytorch)

## 🤝 Contributing

Improvements welcome! Focus areas:
- More backbone architectures (EfficientNet, Vision Transformer)
- Multi-GPU training support
- Mixed precision training
- Additional augmentation strategies

---

**Note**: Code ini designed untuk educational purposes dan research experiments. Untuk production use, consider additional optimizations seperti mixed precision training, distributed training, dan more extensive hyperparameter tuning.