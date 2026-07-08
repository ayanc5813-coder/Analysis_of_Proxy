# 🔍 Analysis-by-Proxy: Layer-wise Localization Analysis in Vision-Language Models

> A simplified educational implementation of **Analysis-by-Proxy**, demonstrating how hidden representations from frozen Vision-Language Models (VLMs) contain localization information across transformer layers.

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![Google Colab](https://img.shields.io/badge/Google-Colab-orange)
![License](https://img.shields.io/badge/License-MIT-green)

</p>

---

# Overview

This project is an educational implementation inspired by the paper:

**Analysis-by-Proxy: Localization Signals in VLMs Operating as Condition Encoders**
(arXiv:2607.06445)

Instead of training an image editing model, this project investigates whether a frozen Vision-Language Model already contains localization information inside its hidden representations.

A lightweight proxy network is trained to predict object bounding boxes from hidden features extracted from different transformer layers.

The project demonstrates that localization capability can be probed without fine-tuning the underlying Vision-Language Model.

---

# Motivation

Modern image editing systems typically use a Vision-Language Model as a **condition encoder**.

```
Image
      +
Instruction
      │
      ▼
Vision Language Model
      │
Hidden Features
      │
      ▼
Image Editing Model
```

Instead of generating text, the VLM only provides hidden embeddings.

This project investigates:

- Which transformer layers contain localization information?
- Can a lightweight proxy decode object locations?
- How does localization quality change across network depth?

---

# Features

- ✅ Frozen Vision-Language Model
- ✅ Hidden state extraction from arbitrary transformer layers
- ✅ Lightweight MLP proxy network
- ✅ Bounding box regression
- ✅ Layer-wise localization analysis
- ✅ Loss visualization
- ✅ Google Colab compatible
- ✅ Free GPU friendly (T4)

---

# Project Structure

```
Analysis-by-Proxy-Colab/
│
├── dataset/
│   └── refcoco_loader.py
│
├── models/
│   ├── qwen_loader.py
│   └── feature_extractor.py
│
├── proxy/
│   └── mlp_proxy.py
│
├── analysis/
│
├── notebooks/
│
└── Analysis_of_Proxy.ipynb
```

---

# Pipeline

```
                Image
                  │
                  ▼
      Vision Language Model
        (Frozen Qwen2-VL)
                  │
                  ▼
      Hidden Layer Features
                  │
                  ▼
         Lightweight Proxy
            (MLP Network)
                  │
                  ▼
      Predicted Bounding Box
                  │
                  ▼
        Localization Analysis
```

---

# Methodology

## Step 1

Load a pretrained Vision-Language Model.

```
Qwen2-VL-2B-Instruct
```

Freeze every parameter.

---

## Step 2

Generate image-text pairs.

Current implementation uses a synthetic dataset containing colored geometric objects and corresponding localization instructions.

Example:

```
Find the location of:

"The red square"
```

---

## Step 3

Extract hidden states.

```
Layer 1

Layer 2

Layer 3

...

Layer N
```

No gradients are computed.

---

## Step 4

Train the proxy.

```
Hidden Features

↓

Linear

↓

ReLU

↓

Linear

↓

Bounding Box
```

Only the proxy network is optimized.

The Vision-Language Model remains frozen.

---

## Step 5

Evaluate different transformer layers.

Example:

```
Layer 4

↓

Train Proxy

↓

Measure Loss

-------------------

Layer 12

↓

Train Proxy

↓

Measure Loss

-------------------

Layer 20

↓

Train Proxy

↓

Measure Loss

-------------------

Layer 27

↓

Train Proxy

↓

Measure Loss
```

Finally, the layer-wise localization performance is visualized.

---

# Current Implementation

This project currently includes

- Frozen Qwen2-VL
- Hidden state extraction
- Proxy MLP
- Bounding box regression
- Layer comparison
- Visualization

---

# Example Result

```
Layer

4   → L1 Loss

12  → L1 Loss

20  → L1 Loss

27  → L1 Loss
```

Lower loss indicates stronger localization information.

---

# Technologies Used

- Python
- PyTorch
- HuggingFace Transformers
- Qwen2-VL
- Google Colab
- Matplotlib

---

# Installation

```bash
git clone https://github.com/yourusername/Analysis-by-Proxy-Colab.git

cd Analysis-by-Proxy-Colab

pip install -r requirements.txt
```

---

# Run

Open the notebook.

```
Analysis_of_Proxy.ipynb
```

Run all cells.

---

# Future Improvements

- Replace synthetic dataset with RefCOCO
- Add RefCOCO+
- Add RefCOCOg
- Compute IoU
- Evaluate every transformer layer
- Token-level localization analysis
- Attention visualization
- Transformer-based proxy
- Multi-layer feature fusion
- Gradio demo
- Real image evaluation

---

# Limitations

This repository is an educational implementation inspired by the paper.

It is **not an official reproduction** of the original research.

Key differences include:

- Synthetic dataset instead of RefCOCO
- Simplified MLP proxy
- Limited layer evaluation
- L1 loss instead of full localization metrics
- Simplified experimental protocol

---

# Paper

Analysis-by-Proxy: Localization Signals in VLMs Operating as Condition Encoders

https://arxiv.org/pdf/2607.06445

---

# Citation

If you use this repository in your research, please cite the original paper.

```bibtex
@article{analysisbyproxy2026,
  title={Analysis-by-Proxy: Localization Signals in VLMs Operating as Condition Encoders},
  author={Baron, Yoav and Dorfman, Sara and Paiss, Roni and Cohen-Or, Daniel and Patashnik, Or},
  journal={arXiv preprint arXiv:2607.06445},
  year={2026}
}
```

---

# Acknowledgements

This project is inspired by the original research presented in **Analysis-by-Proxy: Localization Signals in VLMs Operating as Condition Encoders**.

All credit for the original methodology and scientific contributions belongs to the paper's authors.

This repository is intended solely for educational purposes to help understand the core concepts of layer-wise localization analysis in Vision-Language Models.

---

## ⭐ If you found this project useful, consider giving it a star!
