 
# Predictive Maintenance AI

**An AI-powered machine failure prediction system using Machine Learning.**

Predictive Maintenance AI is a software-based machine learning project that estimates the probability of industrial machine failure using operating sensor measurements. It uses a trained Random Forest classifier and provides predictions through a FastAPI backend and a responsive web dashboard.

**Live Demo:** https://predictive-maintenance-ai-zlrb.vercel.app/

**GitHub Repository:** https://github.com/kapakeerthi157-commits/Predictive-Maintenance-AI

---

## 1. Project Overview

Unexpected machine failures can cause production delays, maintenance costs and equipment downtime.

This project explores how machine learning can help identify potential failures using sensor readings collected from machine operations.

Users enter machine operating values through the web interface. The trained model analyses these values and returns:
- Estimated machine failure probability.
- Failure prediction.
- Risk category (LOW, MEDIUM or HIGH).
- Maintenance recommendation.

This is a predictive analytics prototype, not a live industrial monitoring system.

## 2. Objectives

- Develop a machine failure prediction model using supervised machine learning.
- Perform data cleaning and exploratory data analysis.
- Handle class imbalance during model training.
- Evaluate the model using multiple classification metrics.
- Build a FastAPI backend for model predictions.
- Develop a responsive web interface.
- Deploy the application using Vercel.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| ML algorithm | Random Forest Classifier |
| Model preprocessing | OneHotEncoder, StandardScaler |
| Model storage | Joblib |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Data cleaning and EDA | Google Colab |
| Development environment | VS Code |
| Deployment | Vercel |
| Version control | Git and GitHub |

## 4. Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Source:** UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Dataset details:
- Total records: 10,000
- Normal machine records: 9,661
- Failure records: 339
- Target variable: `Machine failure`

The dataset contains machine operating conditions and failure labels. It is used to train and evaluate the machine learning model.

### Input Features

The model uses six features:

| Feature | Description |
|---|---|
| Type | Machine quality variant (L, M or H) |
| Air temperature | Ambient air temperature in Kelvin |
| Process temperature | Machine process temperature in Kelvin |
| Rotational speed | Machine speed in RPM |
| Torque | Operating torque in Nm |
| Tool wear | Accumulated tool wear in minutes |

The model uses the six operating features rather than the individual failure-mode indicator columns.

## 5. Data Preprocessing

Data preparation and exploratory analysis are performed using Python and Google Colab.

Main steps:
1. Load the original dataset.
2. Inspect the dataset structure and data types.
3. Remove duplicate records.
4. Handle missing values.
5. Convert categorical and target columns into appropriate data types.
6. Inspect the target class distribution.
7. Select the six model input features and target variable.
8. Prepare the data for model training.

The dataset is imbalanced because normal machine records are much more common than failure records.

The Random Forest model uses `balanced_subsample` class weighting to help address this imbalance.

## 6. Machine Learning Model

**Algorithm:** Random Forest Classifier

The model is implemented using a Scikit-learn pipeline.

Configuration:
- Number of trees: 300
- Class weighting: `balanced_subsample`
- Random state: 42
- Minimum samples per leaf: 2
- Categorical preprocessing: One-Hot Encoding
- Numerical preprocessing: Standard Scaling

### Training and Evaluation

The dataset is divided using stratified sampling:

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 7,000 | 70% |
| Validation | 1,000 | 10% |
| Testing | 2,000 | 20% |
| **Total** | **10,000** | **100%** |

The validation set is used to select the classification threshold. Final evaluation is performed on an untouched test set.

**Selected classification threshold: 0.46**

## 7. Model Evaluation Results

The final model achieved the following test results:

| Metric | Result |
|---|---:|
| Accuracy | 97.95% |
| Failure Precision | 72.88% |
| Failure Recall | 63.24% |
| F1-score | 67.72% |
| F2-score | 64.95% |
| ROC-AUC | 97.08% |

### Confusion Matrix

| Actual / Predicted | No Failure | Failure |
|---|---:|---:|
| No Failure | 1,916 | 16 |
| Failure | 25 | 43 |

These results show that the model identifies many normal operating cases correctly, while also detecting a portion of actual failure cases.

Accuracy alone is not sufficient to evaluate this project because machine failures are relatively rare. Failure precision and recall are also important.

## 8. System Architecture

flowchart TD
    A["AI4I 2020 Dataset<br/>10,000 records"] 
    --> B["Data Cleaning and EDA<br/>Google Colab"]

    B --> C["Feature Selection<br/>6 Input Features"]
    C --> D["Stratified Data Splitting"]

    D --> E["Training Data<br/>7,000 Records"]
    D --> F["Validation Data<br/>1,000 Records"]
    D --> G["Test Data<br/>2,000 Records"]

    E --> H["Random Forest Classifier<br/>300 Trees"]
    H --> F
    F --> I["Threshold Selection<br/>0.46"]
    H --> J["Final Model Evaluation"]
    G --> J

    I --> K["Trained Model Artifact<br/>Joblib"]
    J --> L["Model Metadata<br/>Metrics and Configuration"]
    K --> M["Deployment on Vercel"]
    L --> M

    subgraph APPLICATION["DEPLOYED APPLICATION"]
        N["Frontend<br/>HTML, CSS, JavaScript"]
        O["FastAPI Backend"]
        P["Input Validation<br/>and Feature Preparation"]
        Q["Random Forest Prediction"]
        R["Failure Probability<br/>and Risk Assessment"]
        S["Dashboard Results<br/>Recommendation"]

        N -->|"Sensor readings"| O
        O --> P
        P --> Q
        Q --> R
        R --> S
        S -->|"Display results"| N
    end

    M --> O
    M --> N

### Workflow

1. Dataset is inspected and prepared.
2. A Random Forest classifier is trained and evaluated.
3. The trained model and metadata are saved.
4. FastAPI loads the trained model.
5. The user enters machine sensor readings.
6. The backend processes the input and generates a prediction.
7. The dashboard displays the probability, risk category and recommendation.

## 9. Application Features

- Responsive web dashboard.
- Machine sensor input form.
- Machine type selection (L, M and H).
- Real-time API-based prediction requests.
- Failure probability display.
- LOW, MEDIUM and HIGH risk categories.
- Maintenance recommendations.
- Model performance metrics.
- Backend health status.
- Model information page.
- Desktop and mobile browser support.

### Risk Categories

The application displays risk categories using probability bands:

| Failure Probability | Risk Level |
|---|---|
| Below 35% | LOW |
| 35% to below 65% | MEDIUM |
| 65% or above | HIGH |

These are application display categories, not certified industrial safety limits. The classification threshold of 0.46 is used separately to determine the model's failure prediction.

## 10. API Endpoints

The FastAPI backend provides the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Checks backend and model availability |
| GET | `/api/model-info` | Returns model metadata and evaluation metrics |
| POST | `/api/predict` | Predicts failure for one machine reading |
| POST | `/api/predict-batch` | Predicts failure for multiple readings |

### Example Prediction Request

```json
{
  "machine_type": "M",
  "air_temperature": 300,
  "process_temperature": 310,
  "rotational_speed": 1500,
  "torque": 40,
  "tool_wear": 100
}
```

The prediction endpoint returns the estimated failure probability, classification, risk level and recommendation.

Batch prediction accepts up to 200 readings per request.

## 11. Project Structure

```text
Predictive_Maintenance_AI/
│
├── app.py
├── requirements.txt
├── .python-version
├── vercel.json
├── README.md
│
├── dataset/
│   └── README.md
│
├── models/
│   ├── predictive_maintenance_model.joblib
│   └── model_metadata.json
│
├── notebooks/
│   └── colab_data_cleaning_and_eda.py
│
├── public/
│   ├── index.html
│   ├── styles.css
│   └── app.js
│
├── reports/
│
└── src/
    ├── download_dataset.py
    └── train_model.py
```

## 12. Running the Backend Locally

### Prerequisites

- Python 3.11 recommended.
- VS Code.
- Git.
- Required project files and trained model artifacts.

### Step 1: Clone the repository

```bash
git clone https://github.com/kapakeerthi157-commits/Predictive-Maintenance-AI.git
```

### Step 2: Open the project folder

```bash
cd Predictive-Maintenance-AI
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Start the FastAPI backend

```bash
python -m uvicorn app:app --reload
```

The local API will be available at:

- API: http://127.0.0.1:8000
- Health: http://127.0.0.1:8000/health
- API documentation: http://127.0.0.1:8000/docs

The deployed web application is available through the Vercel link above.

## 13. Deployment

The application is deployed using Vercel.

**Live application:**

https://predictive-maintenance-ai-zlrb.vercel.app/

The deployment includes:
- FastAPI backend.
- Trained machine learning model.
- Model metadata.
- HTML, CSS and JavaScript frontend.

The trained model artifact and metadata must be included in the deployment for prediction functionality.

## 14. Limitations

- Predictions are based on the AI4I 2020 benchmark dataset.
- The application does not connect to physical machines or live sensors.
- The model's estimates are not guaranteed to reflect real-world failure conditions.
- The model does not provide a certified safety diagnosis.
- Prediction history is not currently stored in a database.
- Model performance may change when applied to different industrial environments.

This project is intended for educational and demonstration purposes. It should not be used as the sole basis for safety-critical maintenance decisions.

## 15. Future Enhancements

- Integrate live industrial sensor data.
- Add prediction history and database storage.
- Provide downloadable prediction reports.
- Add CSV-based batch prediction through the web interface.
- Implement explainable AI using SHAP.
- Compare Random Forest with other machine learning algorithms.
- Explore Remaining Useful Life prediction.

## 16. Conclusion

Predictive Maintenance AI demonstrates how machine learning can be applied to industrial predictive maintenance.

The project covers the complete workflow, from dataset preparation and model training to backend API development, frontend integration and cloud deployment.

It provides practical experience in Python, data preprocessing, supervised machine learning, model evaluation, FastAPI, web development and deployment.

## 17. References

1. UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset  
   https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

2. Scikit-learn Documentation  
   https://scikit-learn.org/stable/

3. FastAPI Documentation  
   https://fastapi.tiangolo.com/

4. Vercel Documentation  
   https://vercel.com/docs
