from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# ─── Load & Train Model ────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'medicines.csv')

df = pd.read_csv(DATA_PATH)

SYMPTOM_COLS = ['symptom1', 'symptom2', 'symptom3', 'symptom4', 'symptom5']

# Collect all unique symptoms
all_symptoms = set()
for col in SYMPTOM_COLS:
    all_symptoms.update(df[col].dropna().str.strip().tolist())
all_symptoms = sorted(list(all_symptoms))

def build_features(dataframe):
    features = []
    for _, row in dataframe.iterrows():
        symptom_set = set()
        for col in SYMPTOM_COLS:
            val = row.get(col, '')
            if pd.notna(val) and str(val).strip():
                symptom_set.add(str(val).strip())
        vec = [1 if s in symptom_set else 0 for s in all_symptoms]
        features.append(vec)
    return np.array(features)

X = build_features(df)
y = df['disease'].values

# Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X, y)

# Disease → medicine info mapping
disease_info = {}
for _, row in df.iterrows():
    disease_info[row['disease']] = {
        'medicine': row['medicine'],
        'dosage': row['dosage'],
        'precautions': row['precautions'],
        'description': row['description'],
    }


def predict_disease(symptoms_input):
    """Given a list of symptom strings, return top predictions with info."""
    symptom_set = set(s.strip().lower().replace(' ', '_') for s in symptoms_input)
    vec = np.array([[1 if s in symptom_set else 0 for s in all_symptoms]])

    probs = clf.predict_proba(vec)[0]
    classes = clf.classes_

    # Top 3 predictions
    top_indices = np.argsort(probs)[::-1][:3]
    results = []
    for idx in top_indices:
        disease = classes[idx]
        confidence = round(probs[idx] * 100, 1)
        if confidence > 0 and disease in disease_info:
            info = disease_info[disease]
            results.append({
                'disease': disease,
                'confidence': confidence,
                'medicine': info['medicine'],
                'dosage': info['dosage'],
                'precautions': info['precautions'],
                'description': info['description'],
            })
    return results


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', symptoms=all_symptoms)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    symptoms = data.get('symptoms', [])
    if not symptoms:
        return jsonify({'error': 'No symptoms provided'}), 400

    results = predict_disease(symptoms)
    if not results:
        return jsonify({'error': 'Could not determine a condition. Please provide more symptoms.'}), 404

    return jsonify({'results': results})


@app.route('/symptoms', methods=['GET'])
def get_symptoms():
    return jsonify({'symptoms': all_symptoms})


if __name__ == '__main__':
    print("=" * 55)
    print("  NEOMEDICINE — AI Medicine Recommendation System")
    print("=" * 55)
    print(f"  Dataset loaded: {len(df)} conditions")
    print(f"  Symptoms database: {len(all_symptoms)} symptoms")
    print(f"  Model: Random Forest Classifier")
    print("=" * 55)
    print("  Open your browser → http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=True)
