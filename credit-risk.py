# ===============================
# 1. Import Library
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ===============================
# 2. Data Understanding
# ===============================
df = pd.read_csv("/content/loan_data_2007_2014.csv", low_memory=False)
print("Shape awal:", df.shape)

# Filter hanya Fully Paid & Charged Off
df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off'])].copy()
df['loan_status'] = df['loan_status'].map({'Fully Paid':1, 'Charged Off':0})

print("Shape setelah filter target:", df.shape)
print("Distribusi Target:")
print(df['loan_status'].value_counts(normalize=True))

# ===============================
# 3. Exploratory Data Analysis (EDA)
# ===============================
sns.countplot(data=df, x='loan_status')
plt.title("Distribusi Loan Status (0=Charged Off, 1=Fully Paid)")
plt.show()

sns.histplot(df['loan_amnt'], bins=50, kde=True)
plt.title("Distribusi Loan Amount")
plt.show()

sns.boxplot(data=df, x='loan_status', y='loan_amnt')
plt.title("Loan Amount vs Loan Status")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.show()

# ===============================
# 4. Data Preparation (Hybrid Sampling)
# ===============================
selected_cols = ['loan_amnt','term','int_rate','installment','grade',
                 'emp_length','home_ownership','annual_inc','purpose',
                 'dti','delinq_2yrs','revol_util','total_acc','loan_status']

data = df[selected_cols].copy()

# Feature Engineering
if data['int_rate'].dtype == 'object':
    data['int_rate'] = data['int_rate'].str.replace('%','').astype(float)

def clean_emp_length(x):
    if pd.isna(x): return np.nan
    if x == '10+ years': return 10
    if x == '< 1 year': return 0
    if x == 'n/a': return np.nan
    try:
        return int(str(x).split()[0])
    except:
        return np.nan
data['emp_length'] = data['emp_length'].apply(clean_emp_length)

if data['term'].dtype == 'object':
    data['term'] = data['term'].str.replace(' months','').astype(int)

if data['revol_util'].dtype == 'object':
    data['revol_util'] = data['revol_util'].str.replace('%','').astype(float)

data = data.dropna()

# Encode kategorikal
cat_cols = data.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

X = data.drop('loan_status', axis=1)
y = data['loan_status']

print("Distribusi awal:")
print(y.value_counts())

# Hybrid Sampling
rus = RandomUnderSampler(sampling_strategy=0.5, random_state=42)
X_rus, y_rus = rus.fit_resample(X, y)
print("\nDistribusi setelah undersampling:")
print(y_rus.value_counts())

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_rus, y_rus)
print("\nDistribusi setelah hybrid sampling (final):")
print(y_res.value_counts())

# Split train-test
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
)

# Scaling (dibutuhkan untuk MLP & Logistic Regression)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Final shape train:", X_train.shape, "test:", X_test.shape)

# ===============================
# 5. Data Modelling
# ===============================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, class_weight="balanced", n_estimators=200),
    "XGBoost": XGBClassifier(eval_metric="auc", scale_pos_weight=(y==0).sum()/(y==1).sum(), random_state=42, use_label_encoder=False),
    "LightGBM": LGBMClassifier(class_weight="balanced", random_state=42),
    "Neural Network": MLPClassifier(hidden_layer_sizes=(64,32), activation='relu', solver='adam',
                                    max_iter=200, random_state=42)
}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

# ===============================
# 6. Evaluation + Summary Table
# ===============================
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve, average_precision_score
)

results = []

def evaluate_model(model, X_test, y_test, model_name="Model", plot_cm=False):
    # --- Probabilities ---
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:,1]
    else:
        y_proba = model.decision_function(X_test)
        y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())
    
    # --- Predictions ---
    y_pred = model.predict(X_test)
    
    # --- Metrics ---
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    
    results.append({
        "Model": model_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": roc,
        "Avg Precision": ap
    })
    
    # --- Print report ---
    print(f"\n=== {model_name} ===")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {roc:.4f} | Average Precision: {ap:.4f}")
    
    # --- Confusion Matrix (opsional) ---
    if plot_cm:
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix - {model_name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.show()
    
    return y_proba

# ===============================
# ROC Curve Comparison
# ===============================
plt.figure(figsize=(8,6))

for name, model in models.items():
    y_proba = evaluate_model(model, X_test, y_test, name, plot_cm=False)  # jangan show CM disini
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")

# garis random baseline
plt.plot([0,1], [0,1], linestyle="--", color="gray")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison (All Models)")
plt.legend()
plt.show()


# ===============================
# Precision-Recall Curve Comparison
# ===============================
plt.figure(figsize=(8,6))
for name, model in models.items():
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:,1]
    else:
        y_proba = model.decision_function(X_test)
        y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())

    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    plt.plot(rec, prec, label=f"{name} (AP={ap:.2f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")
plt.legend()
plt.show()

# ===============================
# Summary Table (rapi dengan Styler)
# ===============================
results_df = pd.DataFrame(results).round(4)
results_df = results_df.sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)

print("\n===== Summary Table =====")
display(
    results_df.style
        .set_table_styles([
            {"selector": "th", "props": [("background-color", "#f2f2f2"), ("font-weight", "bold")]},
            {"selector": "td", "props": [("text-align", "center")]}
        ])
        .format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}",
            "ROC-AUC": "{:.4f}",
            "Avg Precision": "{:.4f}"
        })
        .highlight_max(subset=["ROC-AUC"], color="lightgreen")
        .highlight_min(subset=["ROC-AUC"], color="salmon")
)

