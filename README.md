# KNN Sentence Classification

This project demonstrates the use of the K-Nearest Neighbors (KNN) algorithm to classify sentences into different categories.

## Project Description

The project consists of the following steps:

1.  A dataset of sentences is generated, categorized into Sports, Science & Innovation, and Animals & Pets.
2.  These sentences are converted into numerical embeddings.
3.  The K-Means algorithm is used to cluster the sentences into three groups.
4.  The cluster assignments from K-Means are used as labels for a KNN classifier.
5.  New sentences are classified using the trained KNN model with different values of K.
6.  The results are presented in a summary table.

## How to Run

1.  **Set up the environment:**
    ```bash
    uv venv
    source .venv/bin/activate
    uv pip install -r requirements.txt
    ```

2.  **Run the script:**
    ```bash
    python knn_classifier.py
    ```

## Results

The script will output:

*   The success rate of the K-Means clustering.
*   A table of new sentences and their predicted groups for K=2.
*   A table of new sentences and their predicted groups for K=3.
*   A table of new sentences and their predicted groups for K=4.
*   A final summary table with all K values.

```
K-Means Clustering Success Rate: 1.00

--- KNN Classification with K=2 ---
                                             Sentence Assigned Group
0             The quarterback threw a touchdown pass.              S
1              The scientist discovered a new planet.              I
2                    My dog loves to chase squirrels.              A
3         The basketball team is on a winning streak.              S
4                 The new AI is a major breakthrough.              I
5                        My cat is very affectionate.              A
6               The soccer player scored a hat-trick.              S
7          The new drug could save millions of lives.              I
8                         I saw a deer in the forest.              A
9                   The baseball game was rained out.              S
10  The new rocket is designed for deep space expl...              I
11              My hamster loves to run on its wheel.              A
12             The hockey team made it to the finals.              S
13  The new gene-editing technology is very promis...              I
14                                I have a pet snake.              A
15                      The golfer hit a hole-in-one.              S
16   The new quantum computer is incredibly powerful.              I
17                                  My bird can talk.              A
18                      The swimmer won a gold medal.              S
19               The new vaccine is highly effective.              I

--- KNN Classification with K=3 ---
                                             Sentence Assigned Group
0             The quarterback threw a touchdown pass.              S
1              The scientist discovered a new planet.              I
2                    My dog loves to chase squirrels.              A
3         The basketball team is on a winning streak.              S
4                 The new AI is a major breakthrough.              I
5                        My cat is very affectionate.              A
6               The soccer player scored a hat-trick.              S
7          The new drug could save millions of lives.              I
8                         I saw a deer in the forest.              A
9                   The baseball game was rained out.              S
10  The new rocket is designed for deep space expl...              I
11              My hamster loves to run on its wheel.              A
12             The hockey team made it to the finals.              S
13  The new gene-editing technology is very promis...              I
14                                I have a pet snake.              A
15                      The golfer hit a hole-in-one.              S
16   The new quantum computer is incredibly powerful.              I
17                                  My bird can talk.              A
18                      The swimmer won a gold medal.              S
19               The new vaccine is highly effective.              I

--- KNN Classification with K=4 ---
                                             Sentence Assigned Group
0             The quarterback threw a touchdown pass.              S
1              The scientist discovered a new planet.              I
2                    My dog loves to chase squirrels.              A
3         The basketball team is on a winning streak.              S
4                 The new AI is a major breakthrough.              I
5                        My cat is very affectionate.              A
6               The soccer player scored a hat-trick.              S
7          The new drug could save millions of lives.              I
8                         I saw a deer in the forest.              A
9                   The baseball game was rained out.              S
10  The new rocket is designed for deep space expl...              I
11              My hamster loves to run on its wheel.              A
12             The hockey team made it to the finals.              S
13  The new gene-editing technology is very promis...              I
14                                I have a pet snake.              A
15                      The golfer hit a hole-in-one.              S
16   The new quantum computer is incredibly powerful.              I
17                                  My bird can talk.              A
18                      The swimmer won a gold medal.              S
19               The new vaccine is highly effective.              I

--- Final Results ---
                                             sentence K=2 K=3 K=4
0             The quarterback threw a touchdown pass.   S   S   S
1              The scientist discovered a new planet.   I   I   I
2                    My dog loves to chase squirrels.   A   A   A
3         The basketball team is on a winning streak.   S   S   S
4                 The new AI is a major breakthrough.   I   I   I
5                        My cat is very affectionate.   A   A   A
6               The soccer player scored a hat-trick.   S   S   S
7          The new drug could save millions of lives.   I   I   I
8                         I saw a deer in the forest.   A   A   A
9                   The baseball game was rained out.   S   S   S
10  The new rocket is designed for deep space expl...   I   I   I
11              My hamster loves to run on its wheel.   A   A   A
12             The hockey team made it to the finals.   S   S   S
13  The new gene-editing technology is very promis...   I   I   I
14                                I have a pet snake.   A   A   A
15                      The golfer hit a hole-in-one.   S   S   S
16   The new quantum computer is incredibly powerful.   I   I   I
17                                  My bird can talk.   A   A   A
18                      The swimmer won a gold medal.   S   S   S
19               The new vaccine is highly effective.   I   I   I
```