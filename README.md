# TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second

This repository contains a replication of models and experiments from the paper **“TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second”**.

The paper introduces a novel approach to tabular data classification using a pretrained transformer. Unlike traditional methods that require training on each new dataset, TabPFN is pretrained on many synthetic tasks, enabling it to make predictions on new datasets **in a single forward pass**. This approach eliminates hyperparameter tuning, long training processes, and ensures very fast predictions. The paper addresses a major challenge in machine learning: designing efficient and accurate models for small tabular datasets.

## Method Overview

TabPFN leverages **in-context learning**, inspired by how models like GPT make predictions without fine-tuning. The key ideas include:

- **Pretraining on Synthetic Datasets:**  
  The model is trained on millions of small synthetic datasets generated from probabilistic models. Through this pretraining, TabPFN learns how features relate to labels, adapts to different data distributions, and quickly solves classification problems with minimal examples.

- **Prediction Without Training:**  
  At test time, the model receives both the labeled training examples and the unlabeled test examples as a single sequence and outputs predictions directly. No gradient descent, backpropagation, or parameter updates are needed.

- **Single Forward Pass Inference:**  
  The entire classification task is completed in a single transformer forward pass, making computation extremely fast (often under 1 second).

## Experiments and Results

The authors evaluated TabPFN on small to medium-sized datasets from **OpenML-CC18** and other benchmark suites. Key findings:

- Outperforms classical ML methods like logistic regression, SVM, KNN, decision trees, and random forests on many small datasets.
- Matches or surpasses advanced AutoML systems (e.g., AutoGluon, TabNet, CatBoost) without any tuning.
- Extremely fast inference since no training is required.
- Performs best on datasets with fewer than 1000 samples and mostly numerical features.

These results demonstrate that a single pretrained model can generalize effectively across many unseen tabular tasks.

## Strengths

- Extremely fast: No training or hyperparameter search required.
- High accuracy on small tabular datasets compared to classical ML methods.
- Simple to use: Works “out-of-the-box”.
- Foundation-model approach: Shows that pretrained models can be applied beyond text and images.
- Ideal for real-world cases with small or expensive-to-label datasets.

## Limitations

- Works best on small datasets (~hundreds to 1,000 rows); performance drops on very large datasets.
- Designed mainly for numerical features; categorical features require preprocessing.
- The pretrained model itself is large, though inference is fast.
- Performance may vary for tasks with many classes or highly complex distributions.

## Quick Start

1. Make sure you have **Python 3.9 or 3.10** installed.
2. Install AutoGluon:

```bash
pip install autogluon
Run the models:

bash
Copy code
python Classification_TabPFN.py
python Regression_TabPFN.py

```

## Resources

Paper Link: [Hugging Face](https://huggingface.co/papers/2207.01848)

Repository: [Git](https://github.com/PriorLabs/TabPFN)
