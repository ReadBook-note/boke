# DBFuzz-RNN: Decision Boundary-Guided Fuzzing for Recurrent Neural Networks

## 📌 Project Introduction
The **DBFuzz-RNN** is a decision boundary-guided fuzz testing method tailored for recurrent neural networks (RNNs). The method integrates boundary-aware seed selection and dual-space-guided mutation to efficiently generate high-value test samples near model decision boundaries. Evaluated on multiple datasets and diverse RNN architectures, DBFuzz-RNN outperforms baseline methods in bug-triggering capability and achieves the highest or near-highest Bug Triggering Rate (BTR) under various experimental settings. Ablation experiments verify that both core modules contribute to the overall performance, where dual-space-guided mutation brings more significant improvements. Moreover, model retraining with the generated test samples effectively enhances RNN robustness, leading to superior accuracy gains on most mixed test sets with a maximum improvement of 14.60%.

## 🛠 Environment Requirements
This project is developed based on Python and TensorFlow-GPU, with the core dependent libraries and verified stable versions listed below. Please configure the following environment before running:

- Python == 3.8.20
- tensorflow-gpu == 2.6.0
- numpy == 1.19.5
- matplotlib == 3.3.4
- scikit-learn == 1.3.2
- scipy == 1.10.1
- pandas == 1.3.4
- tqdm == 4.67.1

## 📊 Dataset & Model Performance
We evaluate the performance of the proposed DBFuzz-RNN on two classic RNN models (LSTM, GRU) with three representative datasets (MNIST, Fashion_MNIST, ECG5000). The detailed experimental performance indicators are shown in the table below:

| Model | Dataset | Test Accuracy |
|-------|---------|---------------|
| LSTM | MNIST | 0.983 |
| LSTM | Fashion_MNIST | 0.886 |
| LSTM | ECG5000 | 0.915 |
| GRU | MNIST | 0.987 |
| GRU | Fashion_MNIST | 0.894 |
| GRU | ECG5000 | 0.900 |
