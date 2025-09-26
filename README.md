# MNIST CNN Model Evolution – Summary Report

This report summarizes the evolution of three CNN models trained on the MNIST dataset, highlighting the design changes, training strategies, and performance improvements.

---

## 📝 Model 1 – Baseline CNN

**Target:**  
- Establish a working CNN for MNIST.  
- Prioritize correctness over efficiency.  
- Achieve ≥99% test accuracy.

**Techniques:**  
- 7 sequential convolutional layers with BatchNorm.  
- No pooling or dropout.  
- Global Average Pooling replaces FC layers.  
- Optimizer: Adam, LR = 0.01.

**Results:**  
- Total Parameters: ~13M  
- Best Training Accuracy: 99.4%  
- Best Test Accuracy: 99.1%

**Analysis:**  
✅ Baseline reaches target accuracy.  
⚠️ Overparameterized for MNIST (13M vs. needed <10k).  
⚠️ No regularization → prone to overfitting.

**Conclusion:**  
- Strong baseline.  
- Next step: reduce parameter count while maintaining accuracy.

---

## 📝 Model 2 – Lightweight CNN

**Target:**  
- Reduce parameters to <8k.  
- Maintain or improve ≥99% test accuracy.  

**Techniques:**  
- Fewer channels (8 filters → 16 filters).  
- Dropout(0.15) added.  
- MaxPooling layers to shrink feature maps.  
- 1×1 convolutions compress channel depth.  
- Final 2×2 conv + GAP, no FC layers.

**Results:**  
- Total Parameters: 7,002  
- Best Training Accuracy: 99.34%  
- Best Test Accuracy: 99.25%

**Analysis:**  
✅ ~42% parameter reduction.  
✅ Accuracy exceeds baseline.  
✅ Dropout + 1×1 conv improved generalization.  
⚠️ Slight redundancy in conv depth (8 ↔ 16 channels).

**Conclusion:**  
- Successful lightweight evolution.  
- Achieves high accuracy with minimal parameters.  
- Next step: push efficiency further with augmentation and schedulers.

---

## 📝 Model 3 – Augmentation + Regularization

**Target:**  
- Improve robustness and test accuracy.  
- Use data augmentation and advanced schedulers.  
- Aim for consistent ≥99.4% test accuracy.

**Techniques:**  
- Base CNN: ~9k parameters.  
- Best Transform: Rotation(10°) + Translation.  
- Dropout(0.05), Label Smoothing (0.1).  
- CosineAnnealingLR scheduler.  
- Optimizer: Adam, LR = 0.01.

**Results:**  
- Total Parameters: 8,954  
- Best Training Accuracy: 98.81%  
- Best Test Accuracy: 99.38%

**Analysis:**  
✅ Accuracy improved over Model 2 (99.25% → 99.38%).  
✅ Data augmentation and label smoothing improved generalization.  
✅ CosineAnnealingLR smoothed convergence.  
⚠️ Train accuracy slightly lower due to stronger regularization.  
⚠️ Test accuracy fluctuates ~99.3–99.4%; not fully stable above 99.4%.

**Conclusion:**  
- Restored high test accuracy with <9k parameters.  
- Next step: tweak dropout, explore **Cutout/Random Erasing**, and **OneCycleLR** for consistent >99.4%.

---

## 📌 Evolution Path Summary

1. **Model 1:** Baseline, accurate but massive (13M params).  
2. **Model 2:** Lightweight (7k params), accuracy improved.  
3. **Model 3:** Efficient (~9k params), augmentation + schedulers pushed test accuracy to 99.38%.

---

## 📊 Model Comparison Table

| Model  | Parameters | Best Train Acc | Best Test Acc | Key Techniques |
|--------|------------|----------------|---------------|----------------|
| Model 1 – Baseline | ~13,000,000 | 99.40% | 99.10% | Simple 7-layer CNN, GAP instead of FC, no dropout |
| Model 2 – Lightweight | 7,002 | 99.34% | 99.25% | Fewer channels, 1×1 convs, MaxPooling, Dropout(0.15), GAP |
| Model 3 – Augmented | 8,954 | 98.81% | 99.38% | Model 2 base + data augmentation, label smoothing, CosineAnnealingLR scheduler, Dropout(0.05) |

---