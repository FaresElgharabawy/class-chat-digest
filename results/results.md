# Class Chat Digest - results

## 1. Message classification (160 hand-written test messages)

| model | accuracy | 95% CI | macro F1 | deadline | decision | request | chatter |
|---|---|---|---|---|---|---|---|
| BoW + LogisticRegression | 0.906 | 0.856-0.950 | 0.907 | 0.91 | 0.86 | 0.99 | 0.88 |
| TF-IDF + LogisticRegression | 0.969 | 0.938-0.994 | 0.969 | 0.97 | 0.96 | 0.97 | 0.96 |
| word2vec average + LogisticRegression | 0.912 | 0.869-0.956 | 0.913 | 0.93 | 0.86 | 0.97 | 0.89 |

Confusion matrix (**TF-IDF + LogisticRegression**):

| true \ pred | deadline | decision | request | chatter |
|---|---|---|---|---|
| deadline | 39 | 0 | 0 | 1 |
| decision | 1 | 38 | 1 | 0 |
| request | 0 | 0 | 39 | 1 |
| chatter | 0 | 1 | 0 | 39 |

## 1b. Stress test (40 Arabizi / noisy messages)

| model | accuracy | macro F1 |
|---|---|---|
| BoW + LogisticRegression | 0.600 | 0.618 |
| TF-IDF + LogisticRegression | 0.775 | 0.778 |
| word2vec average + LogisticRegression | 0.775 | 0.780 |

## 2. Date resolution

- Date correct: **30/30**
- Time correct: **14/14**
