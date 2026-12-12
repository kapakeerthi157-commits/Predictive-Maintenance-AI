# Predictive Maintenance AI — Project Package

A software-only machine-learning project that estimates machine-failure risk from supplied sensor readings. It uses the UCI AI4I 2020 Predictive Maintenance Dataset.

## 1. Architecture

```text
UCI AI4I 2020 CSV
       |
       v
Google Colab: data inspection, cleaning, EDA
       |
       v
Clean CSV exported to project/dataset/
       |
       v
VS Code: src/train_model.py
       |
       +--> Random Forest pipeline + evaluation metrics
       |        |
       |        +--> models/predictive_maintenance_model.joblib
       |        +--> models/model_metadata.json
       |
       v
FastAPI backend (app.py)
       |
       +--> /api/predict
       +--> /api/predict-batch
       +--> /health
       |
       v
HTML / CSS / JavaScript web interface (public/)
       |
       v
Local testing or Vercel deployment
```

## 2. Technology stack

- Python 3.12
- Google Colab for data cleaning and exploratory data analysis
- Pandas and NumPy for data processing
- Scikit-learn Random Forest for supervised classification
- Joblib for model persistence
- FastAPI for the Python API
- HTML, CSS and JavaScript for the web interface
- Vercel Python runtime for deployment

**No Streamlit is used.** No Arduino, ESP32, physical sensors or hardware are required.

## 3. Project structure

```text
Predictive_Maintenance_AI/
├── app.py
├── requirements.txt
├── .python-version
├── vercel.json
├── README.md
├── dataset/
│   └── README.md
├── models/
│   └── .gitkeep
├── notebooks/
│   └── colab_data_cleaning_and_eda.py
├── public/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── reports/
└── src/
    ├── download_dataset.py
    └── train_model.py
```

## 4. Setup in VS Code (Windows)

Open this extracted project folder in VS Code. Open Terminal → New Terminal and run:

```powershell
python --version
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Windows blocks `pip.exe`, keep using `python -m pip` as shown above.

## 5. Get the dataset

Official dataset page:
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

You can download it manually, extract the CSV, and save it as:

`dataset/ai4i2020.csv`

Or try the helper script:

```powershell
python src/download_dataset.py
```

If the download script cannot access UCI from your network, use the official page and place the CSV manually.

## 6. Clean and explore data in Google Colab

1. Open Google Colab.
2. Upload `notebooks/colab_data_cleaning_and_eda.py` or copy its cells into a notebook.
3. Upload the original AI4I CSV when prompted.
4. Run the notebook cells.
5. Download `ai4i2020_clean.csv`.
6. Put it into this project's `dataset` folder and rename it `ai4i2020.csv`.

The notebook performs basic duplicate removal, type conversion, missing-value handling, class-distribution inspection and CSV export. It does not invent or oversample failure records.

## 7. Train the actual ML model

Back in VS Code, with the virtual environment active:

```powershell
python src/train_model.py
```

This creates:
- `models/predictive_maintenance_model.joblib`
- `models/model_metadata.json`
- `reports/evaluation_metrics.json`

The script uses a stratified 80/20 train/test split and reports accuracy, failure-class precision, recall, F1, ROC-AUC and a confusion matrix. Pay particular attention to failure-class recall and precision because the failure class is comparatively rare.

Do not claim a particular accuracy until you run the script and read your own evaluation report.

## 8. Run locally

```powershell
python -m uvicorn app:app --reload
```

Open:
- Web app: http://127.0.0.1:8000
- API health: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

The UI displays a clear message if the model has not yet been trained. Train it before trying predictions.

## 9. API endpoints

### GET `/health`
Checks API availability and whether a trained model file exists.

### GET `/api/model-info`
Returns training metadata when available.

### POST `/api/predict`
Example JSON:

```json
{
  "machine_type": "M",
  "air_temperature": 300.0,
  "process_temperature": 310.0,
  "rotational_speed": 1500,
  "torque": 40.0,
  "tool_wear": 100
}
```

### POST `/api/predict-batch`
Accepts a JSON object with a `readings` array, maximum 200 rows per request.

## 10. Deploy to Vercel

Vercel supports FastAPI on its Python runtime. The app entry point is `app.py`; the static web assets are in `public/`.

1. Create a GitHub repository and upload the project.
2. Do not commit `.venv/`.
3. Commit the trained model artifact `models/predictive_maintenance_model.joblib` and `models/model_metadata.json` if the deployment needs to make predictions. The `.gitignore` excludes model files by default, so force-add only the trained artifact after reviewing it:

```powershell
git add -f models/predictive_maintenance_model.joblib
git add models/model_metadata.json
git add .
git commit -m "Add predictive maintenance project"
git push
```

4. In Vercel, choose **Add New → Project**, import the repository, and deploy.
5. Use the project root as the Root Directory. Vercel should detect FastAPI and the Python runtime.
6. After deployment, open the deployed URL. Check `/health` and then test the prediction page.

Alternatively install the Vercel CLI and deploy from the project folder:

```powershell
npm install -g vercel
vercel
vercel --prod
```

If Vercel's build reports a Python dependency or package-size issue, inspect the build logs first. Avoid adding unrelated packages. Keep the model file small and include only the required project files.

**Important:** The trained model must be present in the deployment bundle. Vercel's serverless filesystem should be treated as temporary/read-only for application data; this project only reads the packaged model and does not rely on writing prediction history to disk.

## 11. Model and project limitations

- This is a binary classification prototype: no failure predicted vs failure predicted.
- It uses five supplied sensor measurements plus machine type.
- The dataset is a benchmark dataset, not a connection to an actual factory.
- The risk bands are display thresholds on the model's estimated failure probability; they are not calibrated safety limits.
- A model output is decision support, not a guarantee. Never use this prototype as the sole basis for safety-critical maintenance decisions.
- The current version does not persist user prediction history or connect to live sensor feeds.

## 12. Suggested future improvements

- Compare Random Forest with Logistic Regression, Decision Tree and XGBoost using the same split/cross-validation protocol.
- Add SHAP explanations after confirming deployment size and runtime compatibility.
- Add CSV batch upload and downloadable prediction reports.
- Add authenticated users and a managed database if prediction history is required.
- Explore NASA C-MAPSS as a separate Remaining Useful Life regression extension.

## 13. Interview explanation

"Predictive Maintenance AI is a software-based machine-learning project that estimates the probability of machine failure from sensor measurements such as air temperature, process temperature, rotational speed, torque and tool wear. I use the AI4I 2020 dataset, clean and explore it in Google Colab, then train and evaluate a Random Forest classifier in Python. I expose the trained model through a FastAPI backend and build a web interface using HTML, CSS and JavaScript. The backend can run locally in VS Code and be deployed on Vercel. It is a prediction prototype based on provided data, not a physical or live machine-monitoring system."

## 14. References

- UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset:
  https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- Vercel FastAPI documentation:
  https://vercel.com/docs/frameworks/backend/fastapi
- Scikit-learn documentation:
  https://scikit-learn.org/stable/
