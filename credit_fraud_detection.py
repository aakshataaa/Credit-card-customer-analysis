"""
=============================================================
  CREDIT CARD FRAUD DETECTION — FINAL ML PROJECT
  Tools: Python, NumPy, Statistics, Applied Data Science
=============================================================
  Dataset: Synthetic (mirrors real Kaggle credit card dataset)
  Problem: Binary Classification (Fraud vs Legitimate)
  Techniques:
    - EDA & Statistical Analysis
    - Feature Engineering
    - Imbalanced Data Handling (SMOTE)
    - Multiple Classifiers + Ensemble
    - Evaluation: ROC-AUC, Precision-Recall, Confusion Matrix
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score, matthews_corrcoef
)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ──────────────────────────────────────────────────────────────
# SECTION 1: SYNTHETIC DATASET GENERATION
# ──────────────────────────────────────────────────────────────

def generate_fraud_dataset(n_legit=9800, n_fraud=200):
    """
    Generate a realistic credit card transaction dataset.
    - 28 PCA-like anonymous features (V1–V28)
    - Amount (transaction value)
    - Hour (time of day)
    - Class: 0 = Legitimate, 1 = Fraud
    Fraud rate ≈ 2% (realistic imbalance)
    """
    # Legitimate transactions
    legit_features = np.random.randn(n_legit, 28)
    legit_amount = np.abs(np.random.lognormal(mean=4.0, sigma=1.5, size=n_legit))
    legit_hour = np.random.randint(0, 24, n_legit)

    # Fraud transactions — shifted distribution (adversarial pattern)
    fraud_features = np.random.randn(n_fraud, 28) + np.random.choice([-2, 2], size=(n_fraud, 28))
    fraud_features[:, 0] -= 3     # V1 strongly negative in fraud
    fraud_features[:, 2] += 4     # V3 strongly positive
    fraud_features[:, 9] -= 5     # V10 extreme shift
    fraud_amount = np.abs(np.random.lognormal(mean=3.0, sigma=2.0, size=n_fraud))
    fraud_hour = np.random.choice(np.arange(0, 6), n_fraud)  # fraud peaks at night

    features_legit = np.column_stack([legit_features, legit_amount, legit_hour])
    features_fraud = np.column_stack([fraud_features, fraud_amount, fraud_hour])

    X = np.vstack([features_legit, features_fraud])
    y = np.array([0] * n_legit + [1] * n_fraud)

    cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "Hour"]
    df = pd.DataFrame(X, columns=cols)
    df["Class"] = y
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ──────────────────────────────────────────────────────────────
# SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
# ──────────────────────────────────────────────────────────────

def eda_analysis(df):
    print("=" * 60)
    print("  SECTION 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print(f"\n📊 Dataset Shape     : {df.shape}")
    print(f"   Total Transactions : {len(df):,}")
    print(f"   Legitimate (0)     : {(df['Class']==0).sum():,}")
    print(f"   Fraud (1)          : {(df['Class']==1).sum():,}")
    fraud_pct = df['Class'].mean() * 100
    print(f"   Fraud Rate         : {fraud_pct:.2f}%")

    print("\n📈 Statistical Summary (Amount by Class):")
    for cls, label in [(0, "Legitimate"), (1, "Fraud")]:
        subset = df[df['Class'] == cls]['Amount']
        print(f"\n   {label}:")
        print(f"     Mean   : ${subset.mean():.2f}")
        print(f"     Median : ${subset.median():.2f}")
        print(f"     Std    : ${subset.std():.2f}")
        print(f"     Skew   : {subset.skew():.3f}")
        print(f"     Kurt   : {subset.kurtosis():.3f}")

    # Statistical test: Are amount distributions different?
    legit_amt = df[df['Class'] == 0]['Amount']
    fraud_amt = df[df['Class'] == 1]['Amount']
    stat, p_val = stats.mannwhitneyu(legit_amt, fraud_amt, alternative='two-sided')
    print(f"\n   Mann-Whitney U Test (Amount):")
    print(f"     U-statistic : {stat:.2f}")
    print(f"     p-value     : {p_val:.6f} {'✅ Significant' if p_val < 0.05 else '❌ Not significant'}")

    # Missing values check
    missing = df.isnull().sum().sum()
    print(f"\n   Missing Values: {missing} (Clean Dataset ✅)")

    # Correlation of features with Class
    correlations = df.corr()['Class'].drop('Class').abs().sort_values(ascending=False)
    print("\n   Top 5 Features Correlated with Fraud:")
    for feat, corr in correlations.head(5).items():
        print(f"     {feat:<10} : {corr:.4f}")

    return correlations


def plot_eda(df):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Credit Card Fraud Detection — EDA", fontsize=16, fontweight='bold')

    # 1. Class distribution
    ax = axes[0, 0]
    class_counts = df['Class'].value_counts()
    bars = ax.bar(['Legitimate', 'Fraud'], class_counts.values, color=['#2196F3', '#F44336'])
    ax.set_title("Class Distribution (Imbalanced)")
    ax.set_ylabel("Count")
    for bar, val in zip(bars, class_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f'{val:,}', ha='center', fontsize=10)

    # 2. Transaction amount by class
    ax = axes[0, 1]
    df[df['Class'] == 0]['Amount'].hist(bins=50, ax=ax, alpha=0.7, color='#2196F3', label='Legit')
    df[df['Class'] == 1]['Amount'].hist(bins=50, ax=ax, alpha=0.7, color='#F44336', label='Fraud')
    ax.set_title("Transaction Amount Distribution")
    ax.set_xlabel("Amount ($)")
    ax.legend()

    # 3. Fraud by hour
    ax = axes[0, 2]
    fraud_hour = df[df['Class'] == 1]['Hour'].value_counts().sort_index()
    ax.bar(fraud_hour.index, fraud_hour.values, color='#FF5722')
    ax.set_title("Fraud Transactions by Hour of Day")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Fraud Count")

    # 4. Feature correlation heatmap (top 10)
    ax = axes[1, 0]
    top_feats = df.corr()['Class'].abs().nlargest(11).index
    sns.heatmap(df[top_feats].corr(), ax=ax, cmap='coolwarm', annot=False, linewidths=0.5)
    ax.set_title("Correlation Heatmap (Top Features)")
    plt.setp(ax.get_xticklabels(), rotation=45, fontsize=7)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)

    # 5. Boxplot V1 — strong fraud indicator
    ax = axes[1, 1]
    df.boxplot(column='V1', by='Class', ax=ax)
    ax.set_title("V1 Distribution by Class")
    ax.set_xlabel("Class (0=Legit, 1=Fraud)")
    plt.sca(ax)
    plt.title("V1 by Class")

    # 6. V3 boxplot
    ax = axes[1, 2]
    df.boxplot(column='V3', by='Class', ax=ax)
    ax.set_title("V3 Distribution by Class")
    ax.set_xlabel("Class (0=Legit, 1=Fraud)")
    plt.sca(ax)
    plt.title("V3 by Class")

    plt.tight_layout()
    plt.savefig("eda_plots.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("\n   EDA plots saved → eda_plots.png")


# ──────────────────────────────────────────────────────────────
# SECTION 3: FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────

def feature_engineering(df):
    print("\n" + "=" * 60)
    print("  SECTION 3: FEATURE ENGINEERING")
    print("=" * 60)

    df = df.copy()

    # Log transform Amount (reduce skew)
    df['Log_Amount'] = np.log1p(df['Amount'])

    # Is night transaction (11pm–5am)?
    df['Is_Night'] = df['Hour'].apply(lambda h: 1 if h <= 5 or h >= 23 else 0)

    # High value transaction flag (> 95th percentile)
    threshold = df['Amount'].quantile(0.95)
    df['High_Value'] = (df['Amount'] > threshold).astype(int)

    # V1–V3 interaction (known strong predictors)
    df['V1_V3_Interact'] = df['V1'] * df['V3']

    # Anomaly score: distance from mean in std units (simple z-score aggregate)
    key_feats = ['V1', 'V3', 'V10']
    for col in key_feats:
        mean, std = df[col].mean(), df[col].std()
        df[f'{col}_zscore'] = (df[col] - mean) / std
    df['Anomaly_Score'] = df[[f'{c}_zscore' for c in key_feats]].abs().mean(axis=1)

    print(f"\n   ✅ New features added:")
    print(f"     Log_Amount      — Log-transformed transaction amount")
    print(f"     Is_Night        — Night-time transaction flag")
    print(f"     High_Value      — Top 5% transaction flag")
    print(f"     V1_V3_Interact  — Interaction term")
    print(f"     Anomaly_Score   — Z-score-based anomaly signal")
    print(f"   Total features now: {df.shape[1] - 1}")

    return df


# ──────────────────────────────────────────────────────────────
# SECTION 4: PREPROCESSING + SMOTE (Manual)
# ──────────────────────────────────────────────────────────────

def manual_smote(X_minority, n_synthetic):
    """
    Manual SMOTE implementation using NumPy.
    Generates synthetic minority samples by interpolating between neighbors.
    """
    n_samples = len(X_minority)
    synthetic = []
    for _ in range(n_synthetic):
        idx1, idx2 = np.random.choice(n_samples, 2, replace=False)
        alpha = np.random.random()
        synthetic_sample = X_minority[idx1] + alpha * (X_minority[idx2] - X_minority[idx1])
        synthetic.append(synthetic_sample)
    return np.array(synthetic)


def preprocess_and_balance(df):
    print("\n" + "=" * 60)
    print("  SECTION 4: PREPROCESSING & CLASS BALANCING (SMOTE)")
    print("=" * 60)

    drop_cols = ['Class', 'Amount', 'V1_zscore', 'V3_zscore', 'V10_zscore']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].values
    y = df['Class'].values

    # Train/Test split (stratified to maintain fraud ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\n   Train size : {X_train.shape[0]:,} | Test size: {X_test.shape[0]:,}")

    # Scale features (RobustScaler — handles outliers better)
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Apply SMOTE to training set only
    fraud_idx = np.where(y_train == 1)[0]
    legit_idx = np.where(y_train == 0)[0]

    n_fraud = len(fraud_idx)
    n_legit = len(legit_idx)
    n_synthetic = n_legit - n_fraud  # balance to 50/50

    X_fraud = X_train_scaled[fraud_idx]
    synthetic_fraud = manual_smote(X_fraud, n_synthetic)

    X_train_balanced = np.vstack([X_train_scaled, synthetic_fraud])
    y_train_balanced = np.hstack([y_train, np.ones(n_synthetic, dtype=int)])

    # Shuffle
    shuffle_idx = np.random.permutation(len(X_train_balanced))
    X_train_balanced = X_train_balanced[shuffle_idx]
    y_train_balanced = y_train_balanced[shuffle_idx]

    print(f"\n   Before SMOTE — Fraud: {n_fraud} | Legit: {n_legit}")
    print(f"   After SMOTE  — Fraud: {n_fraud + n_synthetic} | Legit: {n_legit}")
    print(f"   Balanced ratio: 50% / 50%")

    return (X_train_balanced, X_test_scaled, y_train_balanced, y_test,
            scaler, feature_cols)


# ──────────────────────────────────────────────────────────────
# SECTION 5: MODEL TRAINING & EVALUATION
# ──────────────────────────────────────────────────────────────

def train_and_evaluate(X_train, X_test, y_train, y_test, feature_cols):
    print("\n" + "=" * 60)
    print("  SECTION 5: MODEL TRAINING & EVALUATION")
    print("=" * 60)

    models = {
        "Logistic Regression": LogisticRegression(
            C=0.1, max_iter=500, class_weight='balanced', random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight='balanced',
            min_samples_leaf=2, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=42
        ),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        print(f"\n  ▶ Training: {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        roc_auc = roc_auc_score(y_test, y_prob)
        ap_score = average_precision_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)
        mcc = matthews_corrcoef(y_test, y_pred)

        results[name] = {
            "ROC-AUC": roc_auc,
            "Avg Precision": ap_score,
            "F1 Score": f1,
            "MCC": mcc,
            "y_prob": y_prob,
            "y_pred": y_pred,
        }
        trained_models[name] = model

        print(f"     ROC-AUC          : {roc_auc:.4f}")
        print(f"     Avg Precision    : {ap_score:.4f}")
        print(f"     F1 Score         : {f1:.4f}")
        print(f"     MCC              : {mcc:.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['Legitimate','Fraud'])}")

    # Ensemble Voting Classifier
    print("  ▶ Training: Ensemble Voting Classifier ...")
    ensemble = VotingClassifier(
        estimators=[
            ('lr', models['Logistic Regression']),
            ('rf', models['Random Forest']),
            ('gb', models['Gradient Boosting']),
        ],
        voting='soft'
    )
    ensemble.fit(X_train, y_train)
    y_pred_ens = ensemble.predict(X_test)
    y_prob_ens = ensemble.predict_proba(X_test)[:, 1]

    roc_auc_ens = roc_auc_score(y_test, y_prob_ens)
    ap_ens = average_precision_score(y_test, y_prob_ens)
    f1_ens = f1_score(y_test, y_pred_ens)
    mcc_ens = matthews_corrcoef(y_test, y_pred_ens)

    results["Ensemble"] = {
        "ROC-AUC": roc_auc_ens,
        "Avg Precision": ap_ens,
        "F1 Score": f1_ens,
        "MCC": mcc_ens,
        "y_prob": y_prob_ens,
        "y_pred": y_pred_ens,
    }
    trained_models["Ensemble"] = ensemble
    print(f"     ROC-AUC          : {roc_auc_ens:.4f}")
    print(f"     Avg Precision    : {ap_ens:.4f}")
    print(f"     F1 Score         : {f1_ens:.4f}")
    print(f"     MCC              : {mcc_ens:.4f}")

    # ── Summary Table ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Model':<25} {'ROC-AUC':>10} {'Avg-Prec':>10} {'F1':>8} {'MCC':>8}")
    print("  " + "-" * 61)
    for model_name, metrics in results.items():
        print(f"  {model_name:<25} {metrics['ROC-AUC']:>10.4f} "
              f"{metrics['Avg Precision']:>10.4f} "
              f"{metrics['F1 Score']:>8.4f} {metrics['MCC']:>8.4f}")

    return results, trained_models


# ──────────────────────────────────────────────────────────────
# SECTION 6: VISUALIZATION (ROC, PR, Confusion Matrix)
# ──────────────────────────────────────────────────────────────

def plot_evaluation(results, y_test, trained_models, X_test, feature_cols):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Model Evaluation — Credit Card Fraud Detection", fontsize=16, fontweight='bold')

    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
    model_names = list(results.keys())

    # 1. ROC Curves
    ax = axes[0, 0]
    for (name, metrics), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, metrics['y_prob'])
        ax.plot(fpr, tpr, label=f"{name} (AUC={metrics['ROC-AUC']:.3f})", color=color)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random')
    ax.set_title("ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 2. Precision-Recall Curves
    ax = axes[0, 1]
    for (name, metrics), color in zip(results.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, metrics['y_prob'])
        ax.plot(rec, prec, label=f"{name} (AP={metrics['Avg Precision']:.3f})", color=color)
    ax.set_title("Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 3. Confusion Matrix — Best Model (Ensemble)
    ax = axes[0, 2]
    cm = confusion_matrix(y_test, results['Ensemble']['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
    ax.set_title("Confusion Matrix — Ensemble")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    # 4. Metric Bar Chart
    ax = axes[1, 0]
    metrics_df = pd.DataFrame({
        name: [v['ROC-AUC'], v['Avg Precision'], v['F1 Score'], v['MCC']]
        for name, v in results.items()
    }, index=['ROC-AUC', 'Avg Precision', 'F1 Score', 'MCC'])
    metrics_df.T.plot(kind='bar', ax=ax, color=['#2196F3','#4CAF50','#FF9800','#9C27B0'])
    ax.set_title("Metric Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=8)
    ax.grid(alpha=0.3, axis='y')

    # 5. Feature Importance — Random Forest
    ax = axes[1, 1]
    rf_model = trained_models['Random Forest']
    importance = rf_model.feature_importances_
    top_idx = np.argsort(importance)[-12:]
    ax.barh([feature_cols[i] for i in top_idx], importance[top_idx], color='#4CAF50')
    ax.set_title("Feature Importances — Random Forest")
    ax.set_xlabel("Importance Score")

    # 6. Fraud Probability Distribution
    ax = axes[1, 2]
    fraud_probs = results['Ensemble']['y_prob']
    ax.hist(fraud_probs[y_test == 0], bins=40, alpha=0.7, color='#2196F3', label='Legitimate')
    ax.hist(fraud_probs[y_test == 1], bins=40, alpha=0.7, color='#F44336', label='Fraud')
    ax.axvline(0.5, color='black', linestyle='--', label='Threshold 0.5')
    ax.set_title("Fraud Probability Distribution")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Count")
    ax.legend()

    plt.tight_layout()
    plt.savefig("model_evaluation.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("\n   Evaluation plots saved → model_evaluation.png")


# ──────────────────────────────────────────────────────────────
# SECTION 7: CROSS-VALIDATION + THRESHOLD ANALYSIS
# ──────────────────────────────────────────────────────────────

def cross_validation_analysis(X_train, y_train):
    print("\n" + "=" * 60)
    print("  SECTION 7: STRATIFIED K-FOLD CROSS-VALIDATION")
    print("=" * 60)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models_cv = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight='balanced', random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, random_state=42
        ),
    }

    for name, model in models_cv.items():
        scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='roc_auc', n_jobs=-1)
        print(f"\n   {name}:")
        print(f"     CV ROC-AUC scores : {[f'{s:.4f}' for s in scores]}")
        print(f"     Mean              : {scores.mean():.4f}")
        print(f"     Std               : {scores.std():.4f}")
        print(f"     95% CI            : [{scores.mean()-1.96*scores.std():.4f}, "
              f"{scores.mean()+1.96*scores.std():.4f}]")


def threshold_analysis(results, y_test):
    print("\n" + "=" * 60)
    print("  SECTION 8: OPTIMAL THRESHOLD ANALYSIS")
    print("=" * 60)

    y_prob = results['Ensemble']['y_prob']
    thresholds = np.arange(0.1, 0.9, 0.05)

    best_f1, best_thresh = 0, 0.5
    print(f"\n  {'Threshold':>12} {'Precision':>12} {'Recall':>10} {'F1':>8}")
    print("  " + "-" * 46)

    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        if y_pred_t.sum() == 0:
            continue
        from sklearn.metrics import precision_score, recall_score
        p = precision_score(y_test, y_pred_t, zero_division=0)
        r = recall_score(y_test, y_pred_t)
        f1 = f1_score(y_test, y_pred_t)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
        print(f"  {t:>12.2f} {p:>12.4f} {r:>10.4f} {f1:>8.4f}")

    print(f"\n  ✅ Best Threshold : {best_thresh:.2f} (F1 = {best_f1:.4f})")
    print(f"     Use this threshold in production for optimal Precision-Recall tradeoff.")


# ──────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  CREDIT CARD FRAUD DETECTION — ML FINAL PROJECT")
    print("=" * 60 + "\n")

    # 1. Generate dataset
    print("  Generating synthetic credit card transaction dataset...")
    df = generate_fraud_dataset(n_legit=9800, n_fraud=200)
    print(f"  Dataset created: {df.shape[0]:,} transactions")

    # 2. EDA
    correlations = eda_analysis(df)
    plot_eda(df)

    # 3. Feature Engineering
    df_eng = feature_engineering(df)

    # 4. Preprocessing + SMOTE
    X_train, X_test, y_train, y_test, scaler, feature_cols = preprocess_and_balance(df_eng)

    # 5. Train & Evaluate
    results, trained_models = train_and_evaluate(X_train, X_test, y_train, y_test, feature_cols)

    # 6. Plot evaluation
    plot_evaluation(results, y_test, trained_models, X_test, feature_cols)

    # 7. Cross-validation
    cross_validation_analysis(X_train, y_train)

    # 8. Threshold Analysis
    threshold_analysis(results, y_test)

    print("\n" + "=" * 60)
    print("  ✅ PROJECT COMPLETE")
    print("=" * 60)
    print("\n  Files generated:")
    print("    • eda_plots.png        — Exploratory Data Analysis")
    print("    • model_evaluation.png — ROC, PR, Confusion Matrix")
    print("\n  Summary:")
    best_model = max(results, key=lambda k: results[k]['ROC-AUC'])
    print(f"    Best Model : {best_model}")
    print(f"    ROC-AUC    : {results[best_model]['ROC-AUC']:.4f}")
    print(f"    F1 Score   : {results[best_model]['F1 Score']:.4f}")
    print()


if __name__ == "__main__":
    main()
