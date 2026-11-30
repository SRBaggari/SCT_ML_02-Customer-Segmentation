# SCT_ML_02 – Customer Segmentation Using K-Means Clustering

Groups the customers of a retail store (a shopping mall) by **age**, **annual income** and **spending score** using **K-Means clustering**. The project includes a training script, a prediction script, an interactive Streamlit dashboard and an automated test suite.

> SkillCraft Technology – Machine Learning Internship, Task 02

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sctml02-customer-segmentation.streamlit.app/)

**Live demo:** <https://sctml02-customer-segmentation.streamlit.app/>

![Dashboard overview](screenshots/01_dashboard_overview.png)

---

## Table of contents
1. [Project overview](#project-overview)
2. [Dataset](#dataset)
3. [Algorithms](#algorithms)
4. [Technology stack](#technology-stack)
5. [Project structure](#project-structure)
6. [Installation](#installation)
7. [How to run](#how-to-run)
8. [Results](#results)
9. [Screenshots](#screenshots)
10. [Testing](#testing)

---

## Project overview

**Goal:** split customers into groups with similar buying behaviour, so the store can target each group with suitable marketing.

The pipeline:

```
CSV ─► load & validate ─► clean ─► select features ─► StandardScaler
     ─► Elbow Method + Silhouette Score (k = 2…10) ─► final K-Means
     ─► cluster labels ─► segment names & descriptions ─► save with Joblib
```

Features:
- Data loading with column validation (also accepts the `Genre` spelling used in some copies of the dataset)
- Data cleaning: missing values, duplicate rows, repeated customer IDs, out-of-range values
- Elbow Method and Silhouette Score to choose the number of clusters
- Segment names and descriptions **generated from each cluster's actual averages** (nothing hardcoded per cluster)
- The same preprocessing function is used for training and for prediction
- Streamlit dashboard with sidebar navigation, metric cards and charts
- Upload your own CSV in the dashboard
- 45 automated tests

## Dataset

**Mall Customer Segmentation Data** from Kaggle:
<https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python>

| Column | Description | Used for clustering? |
|---|---|---|
| `CustomerID` | Unique customer ID | ❌ No (just an identifier) |
| `Gender` | Male / Female | ❌ No (used for demographics charts only) |
| `Age` | Age in years | ✅ Yes |
| `Annual Income (k$)` | Annual income in thousands of dollars | ✅ Yes |
| `Spending Score (1-100)` | Score the mall assigns from customer behaviour and spending | ✅ Yes |

200 customers, no missing values, no duplicates. The file is included at `data/Mall_Customers.csv`. To use a fresh copy, download it from Kaggle and replace that file, or upload it on the dashboard sidebar (**Data source → Upload CSV**).

## Algorithms

### StandardScaler
Age (18–70), income (15–137) and spending score (1–99) have different ranges. K-Means uses distances, so a feature with bigger numbers would dominate. `StandardScaler` rescales every feature to mean 0 and standard deviation 1:

$$z = \frac{x - \mu}{\sigma}$$

The scaler is fitted once on the training data, saved, and reused for every prediction.

### K-Means clustering
1. Choose *k* starting centres.
2. Assign each customer to the nearest centre.
3. Move each centre to the average of the customers assigned to it.
4. Repeat steps 2–3 until the centres stop moving.

The model runs 10 times with different starting centres (`n_init=10`) and keeps the best run. `random_state=42` makes results reproducible.

### Elbow Method
For each *k* from 2 to 10 we record the **inertia** (within-cluster sum of squared distances). Inertia always falls as *k* grows. The "elbow" is where adding more clusters stops helping much. The elbow is found automatically: it is the point farthest from the straight line between the first and last points of the curve (the Kneedle idea).

### Silhouette Score
For each customer, it compares the average distance to their own cluster with the average distance to the nearest other cluster. It ranges from −1 to 1; higher means better-separated clusters. **The final *k* is the one with the highest Silhouette Score**, and the Elbow suggestion is shown next to it.

### Segment descriptions
Each cluster's average income and spending are compared with the overall average. More than 0.5 standard deviations above the average counts as *High*, more than 0.5 below as *Low*, and anything in between as *Average*. That income/spending pair gives the segment its name (for example High/High is "Premium Spenders") and a suggested marketing action. If two clusters get the same name, an age hint (Younger/Older) is added.

## Technology stack

| Purpose | Library |
|---|---|
| Language | Python 3.11+ |
| Data handling | Pandas, NumPy |
| Machine learning | Scikit-learn (`KMeans`, `StandardScaler`, `silhouette_score`) |
| Charts | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Model saving | Joblib |
| Testing | Pytest, Streamlit `AppTest` |

## Project structure

```
SCT_ML_02-Customer-Segmentation/
├── app.py                  # Streamlit dashboard
├── train.py                # Train and save the model (CLI)
├── predict.py              # Predict a customer's segment (CLI)
├── requirements.txt
├── pytest.ini
├── README.md
├── .gitignore
├── .streamlit/config.toml  # Dashboard theme
├── data/
│   └── Mall_Customers.csv
├── models/                 # Created by train.py
│   ├── kmeans_model.joblib
│   ├── scaler.joblib
│   ├── model_metadata.joblib   # k scores, label order, segment descriptions
│   ├── clustered_customers.csv
│   └── plots/                  # elbow, silhouette and cluster charts
├── src/
│   ├── config.py           # Paths, column names, settings
│   ├── data_loader.py      # Load + validate CSV
│   ├── preprocessing.py    # Cleaning, feature selection, scaling
│   ├── clustering.py       # Elbow, Silhouette, K-Means training
│   ├── segments.py         # Cluster profiles + names/descriptions
│   ├── pipeline.py         # End-to-end training pipeline
│   ├── model_io.py         # Save/load with Joblib
│   ├── predictor.py        # Input validation + prediction
│   └── visualization.py    # All charts
├── tests/                  # Pytest test suite
└── screenshots/            # Dashboard screenshots
```

## Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd SCT_ML_02-Customer-Segmentation

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## How to run

### 1. Train the model
```bash
python train.py              # choose k automatically (best Silhouette Score)
python train.py --k 5        # or force a number of clusters
python train.py --data path/to/Mall_Customers.csv
```
This prints the cleaning report, the score for every *k*, and each segment's profile. It saves the model, scaler and charts to `models/`.

### 2. Predict a customer's segment (command line)
```bash
python predict.py --age 32 --income 90 --spending 85
```
```
Cluster : 4
Segment : Premium Spenders
Profile : Mostly adults in their 30s-40s (average age 33) with high income (about $87k/year) and high spending (score 82/100).
Action  : Most valuable group: offer loyalty perks, VIP events and premium products.
```
Run `python predict.py` with no arguments to be asked for the values. Invalid input (for example age 15 or a spending score of 150) is rejected with a clear message.

### 3. Launch the dashboard
```bash
streamlit run app.py
```
Open <http://localhost:8501>. Dashboard pages:

| Page | Contents |
|---|---|
| **Dashboard Overview** | Total customers, number of segments, average income, average spending score, cluster scatter plot, segment sizes |
| **Dataset Explorer** | Dataset preview, data-quality checks, summary statistics, gender and age demographics, income and spending distributions, correlation heatmap |
| **Cluster Analysis** | Elbow chart, Silhouette chart, scores table, scatter plots (income vs spending, age vs spending, age vs income) |
| **Customer Segments** | Average age, income and spending for each cluster, description, suggested action, customer list, CSV download |
| **Customer Prediction** | Form for age, income and spending score; shows the predicted segment and plots the customer on the chart |

In the sidebar you can switch to **Upload CSV** or set the **number of clusters** yourself. You can link straight to a page, for example `?page=customer-prediction`.

### 4. Deployment
The dashboard is deployed on **Streamlit Community Cloud**: <https://sctml02-customer-segmentation.streamlit.app/>

It redeploys automatically on every push to `main`. To deploy your own copy, fork this repository, go to <https://share.streamlit.io>, choose **Create app**, select your fork, branch `main` and main file `app.py`, then click **Deploy**.

## Results

Results from `python train.py` on the 200-customer dataset (features: Age, Annual Income, Spending Score; standardised):

| k | Inertia | Silhouette |
|---|---|---|
| 2 | 389.39 | 0.3355 |
| 3 | 295.21 | 0.3578 |
| 4 | 205.23 | 0.4040 |
| 5 | 168.25 | 0.4166 |
| **6** | **133.87** | **0.4284** |
| 7 | 117.01 | 0.4172 |
| 8 | 103.87 | 0.4082 |
| 9 | 93.09 | 0.4177 |
| 10 | 82.39 | 0.4066 |

- The **Elbow Method** suggests *k* = 4, where inertia stops dropping sharply.
- The **Silhouette Score** is highest at *k* = 6 (**0.428**), so the final model uses **6 clusters**. Going from 4 to 6 clusters splits off two groups that differ mainly by age.

| Cluster | Segment | Customers | Avg age | Avg income (k$) | Avg spending |
|---|---|---|---|---|---|
| 0 | Trend-Driven Spenders | 23 | 25.0 | 25.3 | 77.6 |
| 1 | Budget Conscious | 21 | 45.5 | 26.3 | 19.4 |
| 2 | Mainstream Customers (Older) | 45 | 56.3 | 54.3 | 49.1 |
| 3 | Mainstream Customers (Younger) | 39 | 26.8 | 57.1 | 48.1 |
| 4 | Premium Spenders | 39 | 32.7 | 86.5 | 82.1 |
| 5 | Careful Affluent | 33 | 41.9 | 88.9 | 17.0 |

**Key insights**
- **Premium Spenders** (20%) are the most valuable customers: high income and high spending. Loyalty programmes and premium offers suit them.
- **Careful Affluent** (16%) earn as much but spend little, which makes them the biggest opportunity for targeted campaigns.
- **Trend-Driven Spenders** are young customers who spend heavily despite low income. Affordable, trendy products and flash deals suit them.
- The two **Mainstream** groups have the same income and spending but different ages (27 vs 56), so they call for different channels and messaging.

| Elbow Method | Silhouette Score |
|---|---|
| ![Elbow](models/plots/elbow.png) | ![Silhouette](models/plots/silhouette.png) |

![Clusters: income vs spending](models/plots/clusters_income_spending.png)

## Screenshots

| Page | Screenshot |
|---|---|
| Dashboard Overview | ![Overview](screenshots/01_dashboard_overview.png) |
| Dataset Explorer | ![Explorer](screenshots/02_dataset_explorer.png) |
| Cluster Analysis | ![Clusters](screenshots/03_cluster_analysis.png) |
| Customer Segments | ![Segments](screenshots/04_customer_segments.png) |
| Customer Prediction | ![Prediction](screenshots/05_customer_prediction.png) |

## Testing

```bash
python -m pytest
```

45 tests cover:
- **Data loading**: bundled CSV, uploaded bytes, `Genre` alias, missing file, missing columns, empty file
- **Preprocessing**: cleaning of missing, duplicate and out-of-range rows; CustomerID excluded; scaling to mean 0 and std 1; column-order safety
- **K-Means**: Elbow detection, Silhouette-based choice of *k* (recovers 4 known groups in synthetic data), reproducibility, cluster ordering, segment descriptions that match the data
- **Prediction**: save/load round trip; every training customer gets its own cluster back; rejection of invalid inputs
- **Scripts and dashboard**: `train.py` and `predict.py` end to end; every Streamlit page renders without errors; prediction form, manual *k*, upload prompt

---

**Author:** SkillCraft Technology ML Intern · Task SCT_ML_02
