# ⚡ Smart Energy Optimizer (EnergyWise 3D)

An interactive **3D web application** and **Machine Learning forecasting system** that predicts residential appliance electricity consumption (in Watt-hours, **Wh**) using indoor room sensors, outdoor weather data, and time-based patterns—along with actionable tips to reduce energy waste.

---

## 🌐 What's Inside the Web App (5 Tabs)

| Tab | Section | What It Shows |
| :--- | :--- | :--- |
| **1. The House** | Overview | Key consumption metrics (average vs. peak loads) and a 3D house visualizing energy behavior across 24 hours. |
| **2. The Problem** | Energy Analysis | Peak vs. off-peak hours, weekly heatmap, outlier box plot, and sensor-to-energy correlations. |
| **3. The Forecast and Fix** | Live Prediction | Enter sensor readings and time values to get an instant Wh forecast, load category (**Low / Normal / High**), and optimization recommendations. |
| **4. The Brain** | Model Comparison | Side-by-side benchmark of all 5 regression algorithms, Actual vs. Predicted plot, and top feature importances. |
| **5. The Archive** | Dataset Explorer | Sample rows, summary statistics, missing-value audit, and interactive histograms for every numeric column. |

---

## 🤖 Machine Learning Summary

* **Task:** Supervised Learning — Regression (`Appliances` energy usage in Wh)
* **Dataset:** `energydata_complete.csv` — *Appliances Energy Prediction Data Set* (UCI / Kaggle): **19,735** records at 10-minute intervals, **0** missing values
* **Feature Engineering (34 total features):** Cyclical time encoding (`hour_sin`, `hour_cos`), `is_weekend`, indoor mean temperature/humidity, and indoor–outdoor temperature/humidity differentials
* **Test Set Benchmark** (`test_size=0.2`, `random_state=42`):

| Algorithm | MAE (Wh) | RMSE (Wh) | R² Score |
| :--- | :---: | :---: | :---: |
| **Extra Trees Regressor** *(Deployed)* | **27.21** | **60.74** | **0.6313** |
| Random Forest Regressor | 30.66 | 65.69 | 0.5688 |
| KNN Regressor | 30.80 | 67.50 | 0.5447 |
| Decision Tree Regressor | 42.34 | 87.55 | 0.2340 |
| Linear Regression | 51.49 | 89.53 | 0.1990 |

---

## 📁 Repository Structure

```text
Power-Appliance-Machine-Learning-/
├── energydata_complete.csv      # Raw IoT sensor & weather dataset
├── requirements.txt             # Python dependencies
├── server.py                    # Flask backend & ML inference API
├── smartpower_model.joblib      # Trained model (~311 MB — auto-downloaded from Release v1.0)
└── static/
    └── world3d.html             # Interactive 3D frontend (Three.js + Plotly)
```

> **Note about `smartpower_model.joblib`:** Because the trained model is **~311 MB**, it is stored under **GitHub Releases (`v1.0`)** instead of directly in the repository tree. You do **not** have to commit it manually—`server.py` automatically downloads it the first time the prediction or model comparison API is called (or you can place it locally next to `server.py` for offline use).

---

## 🚀 How to Run the Project in VS Code

### Prerequisites
* **Python 3.9+** installed on your machine (make sure **"Add Python to PATH"** is checked during installation on Windows).
* **VS Code** with the official **Python** extension (recommended).
* **Git** (optional—you can also download the repo as a ZIP file).
* An internet connection for the first run (to install packages and download `smartpower_model.joblib` once).

### Step 1 — Get the Project Files
Open a terminal (or **VS Code → Terminal → New Terminal**) and clone the repository:

```bash
git clone [https://github.com/hasan2872005/Power-Appliance-Machine-Learning-.git](https://github.com/hasan2872005/Power-Appliance-Machine-Learning-.git)
cd Power-Appliance-Machine-Learning-
```

*(Alternatively, click **Code → Download ZIP** on GitHub, extract the folder, and open it in VS Code.)*

Open the folder in VS Code:

```bash
code .
```

*(Or use **File → Open Folder…** and select `Power-Appliance-Machine-Learning-`.)*

### Step 2 — Create & Activate a Virtual Environment (Recommended)
Inside VS Code's integrated terminal (`Ctrl + \``):

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt / CMD):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Required Packages
```bash
pip install -r requirements.txt
```

*(If `requirements.txt` doesn't include everything or isn't found, install manually: `pip install flask gunicorn scipy pandas numpy scikit-learn joblib`.)*

### Step 4 — Model File (`smartpower_model.joblib`)
You have two options:
1. **Automatic (Default):** Do nothing—when you open the **The Forecast and Fix** or **The Brain** tab for the first time, `server.py` automatically downloads `smartpower_model.joblib` (~311 MB) from the GitHub Release and saves it next to `server.py`. Wait a minute for the download to finish.
2. **Manual / Offline:** Download the file directly from [Release v1.0 (`smartpower_model.joblib`)](https://github.com/hasan2872005/Power-Appliance-Machine-Learning-/releases/download/v1.0/smartpower_model.joblib) and place it in the root folder next to `server.py` (or inside a `models/` subfolder).

### Step 5 — Run the Flask Server
In the VS Code terminal (make sure you are in the same folder as `server.py`):

```bash
python server.py
```

*(On Windows, if `python` isn't recognized, try `py server.py`.)*

### Step 6 — Open the Web App
Keep the terminal running, open your browser, and visit:

```text
[http://127.0.0.1:5000](http://127.0.0.1:5000)
```

*(Press `Ctrl + C` in the terminal whenever you want to stop the server.)*

---

## 🛠️ Troubleshooting

| Issue | Fix |
| :--- | :--- |
| **`running scripts is disabled` (Windows PowerShell)** | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or switch the VS Code terminal to **Command Prompt (CMD)**. |
| **`Dataset not found`** | Make sure you ran `python server.py` from inside the `Power-Appliance-Machine-Learning-` folder where `energydata_complete.csv` is located. |
| **First click on Prediction / Brain tab is slow** | Normal on the very first request—the app is downloading (~311 MB, first time only) and loading the model into memory. Subsequent predictions run almost instantly. |
| **Offline / download failed** | Manually download `smartpower_model.joblib` from the Release link in Step 4 and paste it next to `server.py`. |
| **Port `5000` is already in use** | Close the other app using port 5000, or run with a different port: `set PORT=5001 && python server.py` (CMD) / `$env:PORT=5001; python server.py` (PowerShell) / `PORT=5001 python server.py` (macOS/Linux). |
| **Model load error / version warning** | Confirm you installed packages inside your active virtual environment (`pip install -r requirements.txt`) and that `smartpower_model.joblib` finished downloading completely (~311 MB). |

---

## 🧰 Tech Stack

* **Machine Learning & Data:** Python, Pandas, NumPy, SciPy, Scikit-learn, Joblib
* **Backend:** Flask, Gunicorn
* **Frontend:** HTML, CSS, JavaScript, Three.js, Plotly

---

## 👥 Team & Credits

* **Al-Hassan** — Data Collection, ML Model Development & Web Testing / Debugging
* **Ahmed** — ML Model Development
* **Shahd** — Full-Stack Web Development

**Special Thanks to Eng. Maher** for his guidance, continuous support, and feedback throughout the project.

*Faculty of Artificial Intelligence — Horus University in Egypt (HUE)*
