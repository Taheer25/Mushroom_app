🍄 Mushroom Classification App

A risk-aware machine learning application that predicts whether a mushroom is edible or poisonous, focusing on interpretability, confidence analysis, and real-world limitations rather than just accuracy.

---

🚀 Live Demo

👉 https://mushroom-classifier-app.streamlit.app/

---

📌 Project Overview

This project goes beyond a basic classifier by presenting predictions in a responsible and interpretable way.

Instead of only outputting a label, the application:

- Provides prediction confidence
- Explains why the prediction was made
- Highlights model and dataset limitations
- Encourages user interaction and exploration

---

🎯 Problem Statement

Mushroom classification is a high-risk problem, where predicting a poisonous mushroom as edible can have serious consequences.

This project focuses on:

- Minimizing dangerous errors
- Presenting predictions responsibly
- Avoiding misleading confidence

---

🧠 Key Features

- ✅ Real-time prediction using user inputs
- 📊 Confidence score with contextual explanation
- ⚠️ Safety warning for real-world usage
- 🔍 Interpretability section ("Why this prediction?")
- 💡 Insight into model behavior and dataset
- 🎨 Clean and structured UI

---

🏗️ Tech Stack

- Python
- Streamlit
- Scikit-learn
- Pandas / NumPy

---

🤖 Model Details

- Algorithm: Random Forest Classifier
- Dataset: UCI Mushroom Dataset
- Type: Supervised Classification

Why Random Forest?

- Handles categorical features effectively
- Captures complex feature interactions
- Reduces overfitting compared to single trees

---

📊 Key Insight

The model achieves very high accuracy because the dataset contains highly separable features.

«Performance is driven more by data structure than model complexity.»

---

⚠️ Important Note

- This model is trained on a structured dataset
- High accuracy does not guarantee real-world reliability
- This tool should not be used for actual mushroom consumption decisions

---

📄 Detailed Project Report

For full analysis, visualizations, and model comparison:

👉 "View Full Report" (./mushroom_project_report_full_visuals.pdf)

---

📂 Project Structure

mushroom-classification-app/
│
├── app.py
├── model.pkl
├── requirements.txt
├── mushroom_project_report_full_visuals.pdf
└── README.md

---

▶️ How to Run Locally

# Clone the repository
git clone https://github.com/taheer25/mushroom-classification-app.git

# Navigate to project folder
cd mushroom-classification-app

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py

👤 Author

Taheer

Taheer

---
