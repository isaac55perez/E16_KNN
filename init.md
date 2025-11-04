
# Gemini Init Document for KNN Sentence Classification

This document provides the initial context for the Gemini CLI to work on this project.

## Project Overview

This project is an exercise to use the KNN algorithm to classify a set of sentences to the nearest centroid based on similitudes.

## Project Tasks

1.  Create 3 groups of small sentences in English, with 30 sentences for each group:
    *   Group S: Sports
    *   Group I: Science and Innovation
    *   Group A: Animals and Pets
2.  Use a tokenizer to transform each sentence into an embedded vector.
3.  Use the K-Means algorithm to classify the dataset into 3 groups (K=3). Add a `kmean_group_id` column to the dataset and calculate the success rate.
4.  Use the `kmean_group_id` as the label for KNN classification.
5.  Generate 20 new random sentences and compute their embedded vectors.
6.  Classify the new sentences using the KNN algorithm with K=2.
7.  Classify the new sentences using the KNN algorithm with K=3.
8.  Classify the new sentences using the KNN algorithm with K=4.
9.  Display a table showing each new sentence and its assigned group for each K value.
10. Create documentation: PRD, plan, tasks, init, and README.

## Technical Stack

*   **Package Manager:** `uv`
*   **Language:** Python
*   **Libraries:** `scikit-learn`, `sentence-transformers`, `pandas`
