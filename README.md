# Fake News Classification System

A machine learning and natural language processing (NLP) web application that classifies **English-language** news articles as **REAL-style** or **FAKE-style**, built with Python, scikit-learn, and Streamlit.

**Live demo:** [https://verify-fact-fake-news-system.streamlit.app/](https://verify-fact-fake-news-system.streamlit.app/)

> **Important:** This system detects *writing patterns* associated with fake news. It does **not** verify whether the content is factually true. Predictions are automated estimates that require fact-checking.

---

## Problem

Fake news spreads quickly through social media and other online platforms, and many readers find it difficult to tell whether an article is trustworthy. This project helps students and online readers become more aware of potentially misleading articles by flagging text that resembles known fake news.

## Features

- Paste a news title and article text, then get a **REAL-style / FAKE-style** prediction
- **Confidence score** and probability breakdown
- **"Why this prediction?"** panel showing the words that pushed the result toward FAKE or REAL
- **Model performance** section (final test performance, model comparison, confusion matrix, and limitations)
- **English-only check**, with a warning for other languages
- Built-in example articles for quick demos
- Clear disclaimers that results require fact-checking

## Dataset

| **Item** | **Details** |
| --- | --- |
| Name | WELFake Dataset |
| Source | [https://zenodo.org/records/4561253](https://zenodo.org/records/4561253) |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Original records | 72,134 labeled news articles |
| Input features | News title and article text |
| Target | `label` (**0 = REAL, 1 = FAKE**) |

**Label verification:** the dataset description and the actual data disagree on the meaning of the labels. We checked sample headlines from each label and found that label 0 contains normal, formal news headlines and label 1 contains sensational, clickbait-style headlines. The project therefore uses **0 = REAL** and **1 = FAKE**.

The dataset files are **not included** in this repository because of their size. Download them from the link above.

**Citation:** Verma, P. K., Agrawal, P., & Prodan, R. (2021). *WELFake dataset for fake news detection in text data* (Version 0.1) [Data set]. Zenodo. [https://doi.org/10.5281/zenodo.4561253](https://doi.org/10.5281/zenodo.4561253)

Related paper: Verma, P. K., Agrawal, P., Amorim, I., & Prodan, R. "WELFake: Word Embedding Over Linguistic Features for Fake News Detection," *IEEE Transactions on Computational Social Systems*. [https://doi.org/10.1109/TCSS.2021.3068519](https://doi.org/10.1109/TCSS.2021.3068519)

### Data cleaning (`check_dataset.py`)

| **Step** | **Records** |
| --- | ---: |
| Original dataset | 72,134 |
| After removing missing or empty title/text | 70,793 |
| Unique texts (8,607 duplicate texts counted) | 62,186 |
| After removing texts that had conflicting labels, then dropping duplicate texts | **62,164** |

Texts that appeared with conflicting labels were removed entirely, and for the remaining duplicate texts only the first record was kept. The cleaned file is saved as `WELFake_Cleaned.csv`, which is the 62,164 articles loaded by `train_model.py`.

| **Label** | **Meaning** | **Articles** |
| --- | --- | ---: |
| 0 | REAL | 34,601 |
| 1 | FAKE | 27,563 |

## Method

1. Combine title and text into one input.
2. **Near-duplicate handling (`apply_reviewed_groups.py`):** similar articles were identified using TF-IDF cosine similarity and reviewed. Pairs of the same article were given a shared `group_id` (union-find grouping), with a label check so that grouped articles always have the same label. 386 reviewed pairs were applied, giving **60,870 groups**. The earliest 84 pairs were reviewed manually; the rest were grouped using automated text-overlap screening that ignores repeated boilerplate text.
3. **Group-aware split (`train_model.py`):** `StratifiedGroupKFold` keeps every group inside a single split, so related articles do not appear in both training and testing sets. The code verifies that no group ID is shared between splits.

| **Dataset** | **Share** | **Articles** | **Groups** |
| --- | --- | ---: | ---: |
| Training | about 60% | 37,298 | 36,525 |
| Validation | about 20% | 12,432 | 12,174 |
| Testing | about 20% | 12,434 | 12,171 |

4. Convert text to features using **TF-IDF** (English stop words removed, up to 50,000 features, unigrams and bigrams, `min_df=2`, sublinear TF), fitted on the training set only.
5. Train two models on the training set and evaluate them on the validation set:
   - **Multinomial Naive Bayes** (baseline)
   - **Logistic Regression** (alternative model)
6. Select the model with the best validation F1-score and save it as `fake_news_model.joblib`, together with `tfidf_vectorizer.joblib` and `metrics.json`.
7. Perform a final evaluation of the best model once on the unseen test set.

## Results

Precision, recall, and F1 are **macro-averaged** over the REAL and FAKE classes.

**Validation comparison (used to select the model):**

| **Model** | **Accuracy** | **Precision** | **Recall** | **F1-Score** |
| --- | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 89.65% | 89.45% | 89.68% | 89.55% |
| **Logistic Regression (selected)** | **95.79%** | **95.81%** | **95.65%** | **95.72%** |

**Final test performance (Logistic Regression, 12,434 unseen articles):**

| **Accuracy** | **Precision** | **Recall** | **F1-Score** |
| ---: | ---: | ---: | ---: |
| **95.59%** | **95.57%** | **95.49%** | **95.53%** |

Confusion matrix on the test set:

| | **Predicted REAL** | **Predicted FAKE** |
| --- | ---: | ---: |
| **Actual REAL** | 6,671 | 250 |
| **Actual FAKE** | 298 | 5,215 |

**Near-duplicate check (after grouping):** out of 12,434 test articles, 172 (1.38%) had a similarity of 0.80 or higher to a training article, and 38 (0.31%) had a similarity of 0.95 or higher. In total, 347 comparisons remain flagged across validation and test. These are possible near-duplicates, not proof of leakage, because many share only boilerplate text. Grouping reduces leakage but cannot guarantee that none remains.

### External Manual Testing

The application was additionally tested using 10 manually selected English-language news articles from external sources: 5 expected REAL-style and 5 expected FAKE-style articles. The articles covered different US-focused and US-related news topics.

| **Evaluation** | **Result** |
| --- | ---: |
| Total articles tested | 10 |
| Expected REAL-style articles | 5 |
| Expected FAKE-style articles | 5 |
| Correct predictions | 10 |
| Incorrect predictions | 0 |
| Sample accuracy | **100%** |
| Average prediction confidence | **75.81%** |

All 10 selected articles received predictions matching their expected REAL-style or FAKE-style labels.

**Note:** This is a small, manually selected external test sample. The 100% result applies only to these 10 articles and does not represent the model's overall accuracy. The expected labels refer to writing-style classifications, not independent verification of factual accuracy. The system identifies writing patterns and does not determine whether an article is factually true or false.

## Limitations

- English-language news only.
- Trained on the WELFake dataset, which is mostly US political news from around 2016–2017. Performance may drop on newer or different topics.
- The 10-article external test is a small, manually selected sample. Its results may not represent the model's overall performance on all news articles.
- Labels in the dataset largely follow the news source, so the model may partly learn source style (headline format, phrasing) rather than whether the claims are true.
- Near-duplicate articles were grouped and kept in the same data split, but some similar articles may remain and could slightly inflate scores.
- The model learns writing style, not facts. A well-written false article may be classified as REAL-style, and a sensational true article as FAKE-style.
- Results are estimates that require fact-checking.

## Team

### VeriTech Duo

- Rany Rane M. Merto
- Kristine Rose Buyan

Final project for **CpE Elec 1**.
Instructor: Issa Joyce C. Carsula.

## Tech stack and libraries

- Python
- [scikit-learn](https://scikit-learn.org/): TF-IDF, Multinomial Naive Bayes, Logistic Regression, evaluation metrics
- pandas, NumPy, SciPy: data handling
- joblib: saving and loading the model
- [Streamlit](https://streamlit.io/): web application
- langdetect: English-language check

## Run locally

```bash
git clone https://github.com/ranyranemerto-cell/Fake-News-Classification-System.git
cd Fake-News-Classification-System
pip install -r requirements.txt
python -m streamlit run app.py
```

To retrain the model, download the dataset, run `check_dataset.py`, then `apply_reviewed_groups.py`, then `train_model.py`.
