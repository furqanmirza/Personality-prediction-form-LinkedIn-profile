# Personality Prediction from LinkedIn Profiles

Predicting a person's Big Five personality traits (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) directly from the text on their public LinkedIn profile — About section, work experience, education, skills, interests, and volunteering history.

This was originally built as a graduate Data Mining project (ASU CSE572) and is presented here in a cleaner, end-to-end format.

**Team:** Furqan Mirza, Princess Luong, Sai Seela

## Why this project matters

Recruiters and hiring teams already read LinkedIn profiles to judge culture fit and soft skills — informally, and inconsistently. This project asks: *can a model learn to do that scoring in a structured, repeatable way directly from profile text?* It's a proof of concept for turning unstructured profile data into a quantifiable personality signal that could plug into candidate screening, team composition, or talent analytics tooling.

## What was built

An end-to-end ML pipeline that takes raw scraped LinkedIn profiles and outputs a 1–5 score for each of the five personality traits:

1. **Labeling** — Since no public dataset pairs LinkedIn text with personality scores, the team used an LLM (OpenAI GPT-3.5/GPT-4o-mini) as a "weak labeler" to generate initial Big Five scores for ~thousands of scraped profiles, creating a usable training set.
2. **Cleaning & feature engineering** — Parsing nested profile fields (experience, education, skills, interests), tokenizing, removing stop words, and stemming the resulting text.
3. **Modeling** — Four different approaches were trained and compared on the same data:
   - Random Forest Regression
   - Gradient Boosting Regression
   - A feed-forward Neural Network (Keras) on bag-of-words features
   - A fine-tuned **BERT** model (PyTorch Lightning) on the raw profile text
4. **Evaluation** — Each model is scored with MAE, MSE, RMSE, R², Max Error, and Explained Variance per trait, so the trade-offs between approaches are visible side by side rather than picking one model blind.

## Results

Mean Absolute Error (MAE) per trait — lower is better. Scores are on a 1–5 scale, so an MAE under ~0.3 means predictions are typically within a third of a point of the label.

| Trait | BERT | Random Forest | Gradient Boosting |
|---|---|---|---|
| Openness | 0.249 | 0.267 | 0.296 |
| Conscientiousness | 0.154 | 0.140 | 0.187 |
| Extraversion | 0.276 | 0.279 | 0.352 |
| Agreeableness | 0.289 | 0.351 | 0.374 |
| Neuroticism | 0.037 | 0.008 | 0.010 |

See [`results/`](results/) for the full comparison chart and BERT training curves.

**Takeaway:** simpler tree-based models hold their own against a fine-tuned BERT model on this dataset size, with BERT showing an edge on the harder-to-predict traits (Openness, Extraversion). This kind of comparison — not just "we used deep learning" — is the actual deliverable of the project.

## Repository structure

```
data/                            scraped + labeled LinkedIn profile data (CSV)
notebooks/
  01_label_profiles_openai.ipynb   LLM-based labeling (local / GPT-3.5)
  02_label_profiles_colab.ipynb    LLM-based labeling (Colab / GPT-4o-mini)
  03_random_forest_regression.ipynb  preprocessing + RF/GB models + metrics
  04_neural_network.ipynb            preprocessing + Keras NN + metrics
  bert/
    01_bert_training.ipynb           BERT fine-tuning (PyTorch Lightning)
    02_bert_accuracy_evaluation.ipynb  loads checkpoint, computes metrics
    03_bert_training_curves.ipynb      training/validation loss plots
results/                         metric charts and the BERT training log
```

## Tech stack

- **Data:** pandas, scraped LinkedIn profile JSON/CSV
- **NLP preprocessing:** NLTK (tokenization, stop words, stemming)
- **Modeling:** scikit-learn (Random Forest, Gradient Boosting), Keras (neural network), Hugging Face Transformers + PyTorch Lightning (BERT)
- **Labeling:** OpenAI API (GPT-3.5-turbo / GPT-4o-mini) used as an automated annotator
- **Evaluation/visualization:** matplotlib

## Skills demonstrated

- Designing a full ML pipeline from raw, unstructured data to a working model — not just training a model on a clean, ready-made dataset
- Solving a missing-labels problem creatively (LLM-as-annotator) when no ground truth dataset exists
- Comparing classical ML, deep learning, and transformer-based approaches fairly on the same problem
- NLP feature engineering and text preprocessing
- Fine-tuning a transformer model (BERT) for a regression task, including checkpointing and resumable training
- Communicating model trade-offs with clear, comparable metrics rather than a single accuracy number

## Running it

1. Install dependencies: `pandas`, `scikit-learn`, `nltk`, `keras`/`tensorflow`, `torch`, `transformers`, `lightning`, `matplotlib`, `openai`.
2. To relabel data, set an `OPENAI_API_KEY` environment variable and run a labeling notebook in `notebooks/`.
3. To reproduce a model, open the corresponding notebook in `notebooks/` (or `notebooks/bert/`) and run top to bottom — each one reads its CSV input from `data/`.

## Note on the data

Profile data was scraped for academic, non-commercial coursework use. The CSVs in `data/` are provided for reproducing the project's results, not for redistribution.
