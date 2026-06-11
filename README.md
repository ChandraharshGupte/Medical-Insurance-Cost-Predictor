# Medical Insurance Cost Prediction System 🏥

A beginner-friendly Machine Learning project built with Python to predict annual medical insurance charges using historical demographic and lifestyle data. The project includes a model training pipeline and an interactive, visually rich frontend interface built using Streamlit.

This project is tailored for undergraduate engineering students learning the fundamentals of Machine Learning (ML) and data visualization.

---

## 📂 Project Structure

```text
Medical_Insurance_Prediction/
│
├── medical_insurance.csv    # Dataset containing demographic and charges data
├── train_model.ipynb        # Jupyter Notebook for Preprocessing, EDA, and Model Training
├── app.py                   # Streamlit web application script (Frontend UI)
├── requirements.txt         # Required Python packages
├── README.md                # Project documentation and guide
├── insurance_model.pkl      # Pickled Linear Regression model and fitted Label Encoders
├── correlation_heatmap.png  # EDA Plot: Pearson Correlation Heatmap
└── charges_distribution.png # EDA Plot: Distribution of Insurance Charges
```

---

## 📊 Dataset & Preprocessing

The model uses the `medical_insurance.csv` dataset, which contains **2,772 rows** and **7 columns**:
*   `age`: Age of primary beneficiary (integer)
*   `sex`: Insurance contractor gender (`female`, `male`)
*   `bmi`: Body mass index (float)
*   `children`: Number of children/dependents covered by health insurance (integer)
*   `smoker`: Smoking habit (`yes`, `no`)
*   `region`: The beneficiary's residential area in the US (`northeast`, `northwest`, `southeast`, `southwest`)
*   `charges`: Individual medical costs billed by health insurance (float - **Target variable**)

### Preprocessing Actions:
1.  **Missing Values**: Checked for null values (none found).
2.  **Categorical Conversion**: Encoded `sex`, `smoker`, and `region` using **Label Encoding** from Scikit-Learn:
    *   `sex`: `female` ➔ `0`, `male` ➔ `1`
    *   `smoker`: `no` ➔ `0`, `yes` ➔ `1`
    *   `region`: `northeast` ➔ `0`, `northwest` ➔ `1`, `southeast` ➔ `2`, `southwest` ➔ `3`

---

## 📈 Model Performance

A **Linear Regression** model was trained using an **80/20 train-test split**. The evaluation metrics on the test set are:

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **R² Score** | `0.7399` | The model explains **~74.0%** of the variance in medical charges. |
| **Mean Absolute Error (MAE)** | `$4,167.30` | On average, the predictions deviate by $4,167.30 from actual values. |
| **Root Mean Squared Error (RMSE)** | `$6,318.42` | Penalisies larger errors. Useful for understanding standard deviation of residuals. |

---

## 🚀 Local Installation & Setup

Follow these steps to run the project on your local machine:

### 1. Clone or Download the Repository
Make sure all files are in the same folder, e.g., `Medical_Insurance_Prediction/`.

### 2. Set Up a Virtual Environment (Recommended)
Open your terminal (PowerShell / Command Prompt on Windows, Terminal on macOS/Linux) and navigate to the project directory:
```bash
# Create a virtual environment named 'venv'
python -m venv venv

# Activate the virtual environment
# On Windows (Command Prompt):
venv\Scripts\activate
# On Windows (PowerShell):
.\venv\Scripts\activate.ps1
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Python Dependencies
Install the required libraries listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Train the Model (Run Jupyter Notebook)
Open and run all cells in `train_model.ipynb` to explore the data, train the Linear Regression model, and generate EDA plots. You can open this using Jupyter Notebook, JupyterLab, or VS Code.
This will generate `insurance_model.pkl`, `correlation_heatmap.png`, and `charges_distribution.png` in your project folder.

### 5. Launch the Streamlit Web Application
Run the Streamlit frontend:
```bash
streamlit run app.py
```
The application will automatically open in your default web browser (typically at `http://localhost:8501`).

---

## ☁️ Deployment to Streamlit Community Cloud

Streamlit Community Cloud is a free platform to host your Streamlit web apps. Follow these steps to deploy:

### Step 1: Upload to GitHub
1.  Create a free account on [GitHub](https://github.com/) if you don't have one.
2.  Create a **New Repository** named `Medical-Insurance-Cost-Predictor`. Keep it **Public**.
3.  Upload the following files to the repository:
    *   `medical_insurance.csv`
    *   `train_model.ipynb`
    *   `insurance_model.pkl` (must be trained locally and uploaded)
    *   `app.py`
    *   `requirements.txt`
    *   `README.md`
    *(Note: You do not need to upload `venv/` or individual EDA png files, though you can if you wish).*

### Step 2: Set Up Streamlit Community Cloud
1.  Go to [Streamlit Community Cloud](https://streamlit.io/cloud) and sign up with your GitHub account.
2.  Click the **Create app** button in the dashboard.

### Step 3: Configure Deployment
1.  Select **I have an app** or connect your GitHub repository directly.
2.  Fill in the deployment details:
    *   **Repository**: Select your GitHub username and the repository `Medical-Insurance-Cost-Predictor`.
    *   **Branch**: Select `main` (or `master`).
    *   **Main file path**: Type `app.py`.
3.  Click **Deploy!**.

### Step 4: Access Your Live Web App
Streamlit will install the dependencies from your `requirements.txt` and launch the server. Within a couple of minutes, your app will be live at a custom URL (e.g. `https://your-app-name.streamlit.app/`)!

---

## 💡 Machine Learning Insights for Students
*   **Feature Importance**: Look at the correlation heatmap (`correlation_heatmap.png`). You will notice a high correlation between `smoker` and `charges`. This shows that smoking habits have the largest positive impact on insurance costs.
*   **Linear Equation**: Linear regression uses the formula:
    $$y = \beta_0 + \beta_1(Age) + \beta_2(Sex) + \beta_3(BMI) + \beta_4(Children) + \beta_5(Smoker) + \beta_6(Region)$$
    Where $\beta_0$ is the intercept, and $\beta_1...\beta_6$ are coefficients.
*   **INR Conversion**: The original dataset charges are in US Dollars ($). The Streamlit app converts predictions to Indian Rupees (INR) using a conversion rate of `1 USD = 83 INR`.
