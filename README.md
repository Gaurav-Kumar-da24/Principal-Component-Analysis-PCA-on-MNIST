# 🟦 Principal Component Analysis (PCA) on MNIST  

**Course:** DA5400 – Foundations of Machine Learning  
**Instructor:** Prof. Arun Rajkumar  
**Student:** Gaurav Kumar *(DA24M006)*  
**Submission Date:** Nov 17, 2024  

This repository contains the solution for **Part 1 of Assignment 3** – applying **Principal Component Analysis (PCA)** on a sampled MNIST dataset.  

---

## 📂 Structure  

```
PCA_MNIST/
│── Assignment3_FML.pdf       # Assignment Statement
│── Report.pdf                # Detailed Report (includes PCA results & analysis)
│── dataset_preprocess.py     # Preprocessing: sample 1000 MNIST images (100 per digit) 
│── P1_PCA.py                 # PCA implementation, variance analysis & reconstruction
│── README.md                 # Documentation for PCA part
```

---

## 📌 Overview  

The task is to:  
1. Perform **PCA from scratch** on 1000 MNIST images.  
2. Visualize **top principal components (eigenfaces)**.  
3. Calculate **explained variance ratio**.  
4. Reconstruct images with different numbers of components.  
5. Identify an **optimal dimension (d)** for digit classification.  

---

## 📂 Dataset  

- **MNIST (1000 images)** – sampled as **100 per digit (0–9)**  
- Source: [HuggingFace MNIST Dataset](https://huggingface.co/datasets/mnist)  

---

## 🔹 Implementation Steps  

- **Preprocessing (`dataset_preprocess.py`)**  
  - Load MNIST parquet file  
  - Randomly sample **100 images per class** (balanced dataset of 1000 images)  
  - Convert images to **28×28 grayscale vectors (784 features)**  

- **PCA (`P1_PCA.py`)**  
  - Compute covariance matrix  
  - Extract **eigenvalues & eigenvectors**  
  - Sort components by variance explained  
  - Project dataset into lower-dimensional space  

- **Analysis**  
  - Visualized **top 10 PCs as images**  
  - Plotted **cumulative variance explained**  
  - Reconstructed images at `d = {10, 50, 100, 150, 200, 300}`  
  - Determined that **~132 components** retain **95% variance**  

---

## 📊 Insights  

- The **first few PCs capture digit strokes and shapes**.  
- **Higher PCs** capture finer/noisy details.  
- **~132 components** are sufficient for downstream digit classification (95% variance retained).  
- Dimensionality reduction balances **efficiency** and **accuracy**.  

---

## ▶️ How to Run  

1. **Install dependencies**  
   ```bash
   pip install numpy pandas matplotlib pillow
   ```  

2. **Preprocess MNIST dataset**  
   ```bash
   python dataset_preprocess.py
   ```  

3. **Run PCA analysis**  
   ```bash
   python P1_PCA.py
   ```  

---

## 📑 References  
- Assignment Statement: [Assignment3_FML.pdf](./Assignment3_FML.pdf)  
- Report & Analysis: [Report.pdf](./Report.pdf)  
- Dataset: [HuggingFace MNIST](https://huggingface.co/datasets/mnist)  
