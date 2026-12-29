# Milk Quality Predictor｜牛奶品質測量器

A statistics course team project implemented as a three-class machine-learning web application. The project explores the relationship between milk attributes and the dataset's grade using descriptive statistics, chi-square tests, ANOVA, and logistic regression. The application was implemented by the repository author with AI-assisted development.

## Features

- Original cream/gold interface and six range sliders: temperature, taste, odor, fat, turbidity and colour.
- Predicts the dataset's grade (low, medium, high) using multiclass logistic regression.
- Python preprocessing with scikit-learn Pipeline and StandardScaler.
- FastAPI endpoint with input validation, same-origin requests, and interactive OpenAPI documentation.
- Dockerfile, reproducible evaluation and API tests.

## Start

Python 3.12 recommended. Python 3.8 is incompatible with the current requirements. On Windows, use the Python Launcher to explicitly select Python 3.12:

```cmd
py -3.12 -m venv .venv312
.venv312\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

On Linux/macOS, use `python3.12 -m venv .venv` and `source .venv/bin/activate` instead of the first two commands.

Visit http://127.0.0.1:8000. API documentation: http://127.0.0.1:8000/docs.

Docker (optional):
```bash
docker build -t milk-quality .
docker run --rm -p 8000:8000 milk-quality
```

## Model and evaluation

The provided dataset contains 1,059 rows and eight columns. The original project excluded 17 records with temperature 90 and grade low, leaving 1,042 rows, and excluded pH based on its exploratory ANOVA analysis. These historical decisions are retained for comparability; removing rows based on the target is a limitation, and statistical significance alone cannot demonstrate predictive utility.

The original CSV has a typo in temperature's column name (`Temprature`), retained internally. The API uses `Temperature`.

The updated evaluation fits StandardScaler on training data only. The full CSV contains **976 exactly duplicated rows**. Since identical predictor patterns may appear across a random split, we also evaluate a group-held-out split based on the six-feature combinations.

| Evaluation | Train | Test | Accuracy | Macro F1 | Shared feature patterns |
|---|---:|---:|---:|---:|---:|
| Stratified row split, 30% test | 729 | 313 | 81.15% | 0.8076 | 48 |
| Group-held-out split, 30% groups | 668 | 374 | 39.57% | 0.3870 | 0 |

The difference highlights limited generalization to unseen feature patterns. Neither result is independent external validation. The interactive demo model is separately trained on all retained rows; the reported metrics come from the held-out experiments, not its training predictions. These are educational predictions of dataset labels, **not evidence of food safety**.

Run `python model.py` to reproduce the evaluation. Saved results: `metrics.json`.

## Tests

```bash
python -m unittest discover -s tests -v
```

Four API/data tests passed in the development environment. The project author confirmed the app starts on Windows with Python 3.12. Docker build has not yet been performed.

## Project structure

- `app.py` — FastAPI service
- `model.py` — data loader, training, and metrics
- `static/` — original HTML/CSS interface, cleaned JavaScript
- `milknew.csv` — original course dataset
- `metrics.json` — evaluation results
- `legacy/` — historical team notebook (outputs removed) and original Flask backend; preserved as reference, not the supported execution path. The notebook has not been re-executed.
- `tests/` — API regression tests

## Attribution and dataset

Originally submitted as a team coursework project; the repository author developed the software with AI assistance. The original report's team roster and student numbers are intentionally omitted. The project author identifies Kaggle as the dataset source. The supplied CSV contains 1,059 records and eight columns. A likely matching listing is [Milk Quality Prediction](https://www.kaggle.com/datasets/cpluzshrijayan/milkquality); the exact source version and redistribution license have not yet been verified. The dataset remains attributed to its Kaggle source; its redistribution terms should be confirmed before further reuse. There are no application credentials or hard-coded external tracking scripts in the supported application.
