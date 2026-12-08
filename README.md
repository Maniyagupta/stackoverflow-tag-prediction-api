# ChatGPT — Stack Overflow Tag Prediction

A reproducible proof-of-concept (POC) that predicts the **primary Stack Overflow tag** from a question title using the supplied `stackoverflow_posts.csv`.

This project implements and compares two approaches:

1. **Machine Learning:** TF-IDF + Logistic Regression.
2. **Deep Learning:** PyTorch Embedding + Bidirectional LSTM (BiLSTM).

The objective is to evaluate how traditional machine learning and deep learning perform on the same text-classification task.

## 1. Project Deliverables

| Component | File |
|---|---|
| Dataset | `stackoverflow_posts.csv` |
| ML training script | `src/ChatGPT_train_ml.py` |
| Deep learning training script | `src/ChatGPT_train_deep_learning.py` |
| Prediction script | `src/ChatGPT_predict.py` |
| ML trained model | `models/ChatGPT_ML_TFIDF_LogisticRegression.joblib` |
| Deep learning trained model | `models/ChatGPT_DeepLearning_BiLSTM.pt` |
| ML evaluation report | `reports/ChatGPT_ML_metrics.json` |
| Deep learning evaluation report | `reports/ChatGPT_BiLSTM_metrics.json` |
| Tests | `tests/test_project.py` |
| Optional BERT implementation | `src/ChatGPT_train_bert.py` |

## 2. Dataset Description

The supplied CSV contains the following columns:

- `post_id`
- `tag_name`
- `tag_id`
- `tag_position`
- `title`

A Stack Overflow post can have multiple tags, so the dataset may contain multiple rows for one post.

For this project, the row with the smallest `tag_position` (normally position 0) is selected as the primary tag.

The models use the 15 most frequent primary tags by default. This reduces the number of rare classes and makes the proof of concept more manageable.

This is a single-label classification task: the models predict one primary tag rather than all tags associated with a post.

## 3. Environment Setup

Python 3.10 or newer is recommended.

Create and activate a virtual environment:

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the classical machine-learning dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install PyTorch for the deep-learning model:

```powershell
python -m pip install torch
```

## 4. Machine Learning Model

### TF-IDF + Logistic Regression

The first model uses a traditional machine-learning approach.

**TF-IDF (Term Frequency–Inverse Document Frequency)** converts text into numerical features based on word importance.

**Logistic Regression** learns relationships between these features and the Stack Overflow tags.

The training process:

1. Loads and prepares the dataset.
2. Selects the 15 most frequent primary tags.
3. Splits the data into 80% training and 20% testing.
4. Converts titles into TF-IDF features using word unigrams and bigrams.
5. Trains a class-balanced Logistic Regression classifier.
6. Evaluates the model using accuracy, macro-F1 and weighted-F1.
7. Saves the trained model and evaluation report.

Run the training script:

```powershell
python src/ChatGPT_train_ml.py
```

### Test a prediction

After training, run:

```powershell
python src/ChatGPT_predict.py "How do I read a CSV file using Python?"
```

Example prediction:

```text
python    0.6665
c#        0.1052
php       0.0416
c++       0.0308
iphone    0.0225
```

The model's top prediction is `python`.

## 5. Deep Learning Model

### PyTorch Bidirectional LSTM (BiLSTM)

The second model uses a neural network to learn patterns in sequences of words.

The architecture consists of:

1. An embedding layer that converts words into dense numerical vectors.
2. A bidirectional LSTM that processes the title from left to right and right to left.
3. A dropout layer to help reduce overfitting.
4. A fully connected classification layer that predicts the primary tag.

The model is trained using:
- AdamW optimizer.
- Cross-entropy loss.
- 8 training epochs.
- Batch size of 64.
- Maximum vocabulary size of 30,000.
- Random seed of 42.

Run the training script:

```powershell
python src/ChatGPT_train_deep_learning.py --epochs 8 --batch-size 64
```

The trained model checkpoint and evaluation report are saved under `models/` and `reports/`.

## 6. Model Evaluation and Comparison

Both models were evaluated using the same dataset and stratified 80/20 train-test split.

The dataset contained 3,020 posts across the 15 selected classes:

- Training samples: 2,416
- Testing samples: 604

### Actual experimental results

| Evaluation Metric | Logistic Regression | BiLSTM |
|---|---:|---:|
| Accuracy | 53.97% | 43.54% |
| Macro-F1 | 52.56% | 34.24% |
| Weighted-F1 | 54.35% | See BiLSTM report |

### Interpretation

The TF-IDF + Logistic Regression model achieved better accuracy and macro-F1 than the BiLSTM model.

This shows that traditional machine-learning methods can perform competitively on relatively small text-classification datasets.

The BiLSTM model also learned useful patterns during training, with its accuracy improving from approximately 19.04% in the first epoch to 43.54% in the eighth epoch.

The results demonstrate that deep learning does not always outperform traditional machine learning.

These are proof-of-concept results, not production acceptance criteria.

## 7. Optional BERT Experiment

The project also includes an optional BERT fine-tuning implementation.

BERT is a transformer-based deep-learning architecture that can capture contextual relationships between words.

To run this experiment, install the additional dependencies:

```powershell
python -m pip install -r requirements-bert.txt
```

Then run:

```powershell
python src/ChatGPT_train_bert.py --epochs 2 --batch-size 8
```

The first run downloads the pretrained `bert-base-uncased` checkpoint.

A GPU is recommended, although training may also be possible on a CPU with considerably longer execution time.

**Note:** BERT is an optional experiment. Its trained weights are not included in the current deliverables.

## 8. Testing

Run the project tests with:

```powershell
python -m pytest -v
```

These tests provide basic checks for project functionality and data preparation.

## 9. Limitations and Future Improvements

The current proof of concept has several limitations:

- Only the primary tag is predicted.
- Only the question title is used; the question body is not included.
- Only the 15 most frequent primary tags are considered.
- The dataset is relatively small.
- The BiLSTM model may benefit from more training data and hyperparameter tuning.
- The models have not been deployed as production services.

Potential future improvements include:

- Predicting multiple tags per question.
- Including question descriptions and bodies.
- Increasing the size and diversity of the training dataset.
- Experimenting with pretrained transformer models such as BERT.
- Hyperparameter tuning and cross-validation.
- Adding an API for real-time predictions.
- Monitoring model performance and changes in tag distributions.

## 10. POC-to-Production Alignment

The supplied *From POC to Prod - Intro.pdf* highlights important practices for moving machine-learning projects towards production.

This project follows several of these recommendations:

- Meaningful code and directory organization.
- Reproducible training scripts.
- Saved model artifacts.
- Evaluation reports and documented metrics.
- Separation of training and prediction code.
- Basic automated tests.

Before production deployment, additional work would be required, including:

- Version control and model version tracking.
- More extensive automated tests.
- Monitoring and logging.
- Data and model validation.
- API authentication and rate limiting.
- Deployment as a microservice.
- Privacy and security reviews.

The current implementation is a proof of concept and does not claim to be production-ready.

## 11. Conclusion

This project demonstrates two approaches to predicting Stack Overflow tags from question titles.

The TF-IDF + Logistic Regression model achieved **53.97% accuracy**, while the PyTorch BiLSTM achieved **43.54% accuracy**.

The traditional machine-learning model performed better in this experiment. This highlights the importance of evaluating different algorithms rather than assuming that a more complex model will always provide better results.

Both models were trained, evaluated and saved, fulfilling the machine-learning and deep-learning components of the project.