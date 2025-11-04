
# Product Requirements Document (PRD) for KNN Sentence Classification

## 1. Introduction

This document outlines the product requirements for a project that uses the K-Nearest Neighbors (KNN) algorithm to classify sentences into predefined categories. The goal is to demonstrate the application of KNN in natural language processing (NLP) tasks.

## 2. Project Goal

The primary goal of this project is to build a system that can classify sentences into one of three categories (Sports, Science & Innovation, Animals & Pets) using the KNN algorithm. The project will also involve using K-Means clustering to initially group the sentences and then use these groups as labels for the KNN classifier.

## 3. Features

*   **Data Generation:** Create a dataset of 90 sentences, with 30 sentences for each of the three categories.
*   **Sentence Embedding:** Transform sentences into numerical vectors using a pre-trained tokenizer model.
*   **K-Means Clustering:** Apply K-Means clustering (K=3) to group the sentences and determine a "kmean group id".
*   **KNN Classification:** Implement a KNN classifier to assign new sentences to one of the three categories based on the `kmean_group_id`.
*   **Evaluation:** The classification results will be evaluated for different values of K (2, 3, and 4).
*   **Reporting:** The final output will be a table summarizing the classification of new sentences for different K values.

## 4. User Flow

1.  A dataset of sentences is created and categorized.
2.  The sentences are converted into vector embeddings.
3.  K-Means clustering is applied to the embeddings to create initial groupings.
4.  A set of new, uncategorized sentences is provided.
5.  The KNN algorithm classifies the new sentences.
6.  The results are displayed in a clear, tabular format.

## 5. Technical Requirements

*   **Programming Language:** Python
*   **Package Manager:** `uv`
*   **Libraries:**
    *   `scikit-learn` for K-Means and KNN algorithms.
    *   `sentence-transformers` for sentence embedding.
    *   `pandas` for data manipulation and display.
*   **Environment:** A virtual environment managed by `uv`.

## 6. Success Metrics

*   The K-Means clustering should achieve a reasonable success rate in grouping the initial sentences.
*   The KNN classifier should successfully classify the new sentences.
*   The final report should clearly present the classification results for different K values.
