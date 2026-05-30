# NEOMEDICINE — AI Medicine Recommendation System

## 🚀 Quick Start in PyCharm

### Step 1: Open Project
1. Open **PyCharm**
2. Go to `File → Open` and select the `neomedicine` folder

### Step 2: Set Up Virtual Environment
1. Go to `File → Settings → Project → Python Interpreter`
2. Click the gear icon → `Add Interpreter → Add Local Interpreter`
3. Choose **Virtualenv Environment** → **New** → Click OK

### Step 3: Install Dependencies
Open PyCharm's **Terminal** (bottom panel) and run:
```bash
pip install -r requirements.txt
```

### Step 4: Run the App
- Open `app.py`
- Click the **green ▶ Run button** (top right), OR
- Right-click `app.py` → `Run 'app'`

### Step 5: Open in Browser
Visit: **http://127.0.0.1:5000**

---

## 📁 Project Structure
```
neomedicine/
├── app.py                  ← Main Flask application (ML + routing)
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
├── data/
│   └── medicines.csv       ← Disease-symptom-medicine dataset
└── templates/
    └── index.html          ← Elegant frontend UI
```

---

## 🧠 How It Works
1. User selects symptoms from the intelligent search UI
2. Symptoms are sent to the Flask backend via API call
3. A **Random Forest Classifier** (scikit-learn) predicts the most likely conditions
4. Top 3 diagnoses are returned with medicine, dosage & precautions

---

## ⚠️ Medical Disclaimer
This application is for **educational purposes only**.  
It does **NOT** replace professional medical consultation.  
Always consult a licensed physician for medical advice.

---

## 🛠 Tech Stack
| Layer      | Technology               |
|------------|--------------------------|
| Backend    | Python · Flask           |
| ML Model   | scikit-learn Random Forest |
| Data       | Pandas · NumPy           |
| Frontend   | HTML5 · CSS3 · Vanilla JS |
| Design     | Dark medical theme       |
