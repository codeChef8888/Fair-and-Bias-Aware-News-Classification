# Notebooks Overview

This directory contains Jupyter notebooks that explore various aspects of news classification using machine learning techniques. The notebooks demonstrate both practical implementations and theoretical insights into text classification models.

## Notebooks

### 1. Fair & Bias Aware News Classification

This notebook focuses on building a news classification model with an emphasis on fairness and bias awareness. It includes:

- **Data Loading and Exploration**: Utilizes the AG News dataset to explore category distributions and word counts.
- **Text Preprocessing**: Implements a custom pipeline to clean and tokenize text data.
- **Feature Extraction**: Uses TF-IDF to convert text data into numerical features.
- **Model Training**: Trains a Multinomial Naive Bayes model for classification.
- **Model Evaluation**: Evaluates performance using classification metrics and confusion matrices.
- **Bias and Fairness Analysis**: Investigates potential biases and explores mitigation strategies using libraries like AIF360 and Fairlearn.

### 2. Naive Bayes from Scratch with Laplace Smoothing

This notebook provides a detailed implementation of the Naive Bayes algorithm from scratch, including:

- **Dataset Preparation**: Uses a toy dataset for sentiment classification and a larger dataset from the 20 Newsgroups corpus.
- **Preprocessing and Vocabulary Building**: Tokenizes text data and builds a vocabulary.
- **Model Implementation**: Implements Naive Bayes with Laplace smoothing.
- **Model Evaluation**: Compares the scratch implementation with scikit-learn's MultinomialNB model.
- **Confusion Matrix Analysis**: Visualizes confusion matrices to understand model performance.

### Performance Comparison

The notebook also includes a comparison between the scratch implementation and scikit-learn's MultinomialNB model:

#### Confusion Matrix for Scikit-learn Naive Bayes Model

| True \ Predicted  | Atheism  | Computer graphics | Science.space | Religion |
|------------------ |--------- |-------------------|---------------|----------|
| Atheism           | 89       | 0                 | 1             |  2       |
| Computer graphics | 0        | 118               | 3             |  0       | 
| Science.space     | 0        | 1                 | 118           |  1       |
| Religion          | 8        | 2                 | 1             |  63      |     

#### Confusion Matrix for Scratch Naive Bayes Model

| True \ Predicted  | Atheism  | Computer graphics | Science.space | Religion |
|------------------ |--------- |-------------------|---------------|----------|
| Atheism           | 88       | 0                 | 1             |  3       |
| Computer graphics | 0        | 118               | 3             |  0       | 
| Science.space     | 0        | 1                 | 118           |  1       |
| Religion          | 9        | 1                 | 1             |  63      |   


#### Performance Metrics

- **Accuracy**: Scratch: 0.9509, Scikit-learn: 0.9533
- **Precision**: Scratch: 0.9512, Scikit-learn: 0.9537
- **Recall**: Scratch: 0.9509, Scikit-learn: 0.9533
- **F1-score**: Scratch: 0.9504, Scikit-learn: 0.9528

## Getting Started

To run these notebooks, ensure you have the necessary Python packages installed. You can install them using:

```bash
pip install pandas numpy scikit-learn nltk spacy datasets aif360 fairlearn
```

Open the notebooks in Jupyter and execute the cells sequentially to reproduce the analyses.

## Conclusion

These notebooks provide a comprehensive exploration of news classification, demonstrating both practical implementations and theoretical insights into machine learning models. They highlight the importance of fairness in model development and offer a detailed comparison of custom and library-based implementations.
