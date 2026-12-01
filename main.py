import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, AdaBoostClassifier, GradientBoostingClassifier, AdaBoostRegressor, GradientBoostingRegressor, StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

# Try importing xgboost (optional)
try:
    import xgboost as xgb
    has_xgb = True
except ImportError:
    has_xgb = False


# Load dataset (UCI Wine Quality — red)
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv'
df = pd.read_csv(url, sep=';')
print('Shape:', df.shape)
df.head()

# Exploratory data analysis (brief)
'''
    Show basic statistics
    Plot distribution of target (quality)
    Create a binary classification target: good (quality >=7) vs bad (<7) for classification exercises
'''

# Basic stats
print(df.describe())

# Distribution of quality
plt.figure(figsize=(6,4))
sns.countplot(x='quality', data=df)
plt.title('Distribution of Wine Quality (original scores)')
plt.show()

# Binary target for classification
df['quality_label'] = (df['quality'] >= 7).astype(int)  # 1 -> good, 0 -> not good
print('Counts (good=1):')
print(df['quality_label'].value_counts())



# Prepare features and train/test split
'''
    We will prepare two pipelines: one for classification (predict good/bad) and one for regression (predict numeric quality).
    We'll scale features where relevant.
'''

X = df.drop(columns=['quality','quality_label'])
y_clf = df['quality_label']
y_reg = df['quality']

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.25, random_state=42, stratify=y_clf)
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.25, random_state=42)

print('Classification train size:', X_train_clf.shape)
print('Regression train size:', X_train_reg.shape)




# Baseline models
'''
Train simple Decision Tree baseline for classification and regression so students have a reference point.
'''

# Classification baseline
dt_clf = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_clf.fit(X_train_clf, y_train_clf)
y_pred_dt = dt_clf.predict(X_test_clf)
print('Decision Tree (clf) accuracy:', accuracy_score(y_test_clf, y_pred_dt))

# Regression baseline
dt_reg = DecisionTreeRegressor(max_depth=6, random_state=42)
dt_reg.fit(X_train_reg, y_train_reg)
y_pred_dt_reg = dt_reg.predict(X_test_reg)
print('Decision Tree (reg) RMSE:', mean_squared_error(y_test_reg, y_pred_dt_reg))





# Bagging (Random Forest)
'''
Concept (short): Bagging trains many decision trees on bootstrap samples and averages their predictions. Good at reducing variance.
We will train RandomForest for classification and regression and compare to the Decision Tree baseline.
'''

# Random Forest (classification)
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X_train_clf, y_train_clf)
y_pred_rf = rf_clf.predict(X_test_clf)
print('RandomForest (clf) accuracy:', accuracy_score(y_test_clf, y_pred_rf))

# Random Forest (regression)
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X_train_reg, y_train_reg)
y_pred_rf_reg = rf_reg.predict(X_test_reg)
print('RandomForest (reg) RMSE:', mean_squared_error(y_test_reg, y_pred_rf_reg))


# Visualization
importances = rf_clf.feature_importances_
feat_names = X.columns
imp_df = pd.Series(importances, index=feat_names).sort_values(ascending=False)
plt.figure(figsize=(8,5))
imp_df.head(10).plot(kind='bar')
plt.title('Top 10 Feature Importances (RandomForest - clf)')




# Boosting (AdaBoost and GradientBoosting)
'''
Concept (short): Boosting trains learners sequentially where each new model focuses on mistakes of the previous ones (reduces bias).
We'll run AdaBoost and GradientBoosting and compare.
'''
# AdaBoost (classification)
adb_clf = AdaBoostClassifier(n_estimators=100, random_state=42)
adb_clf.fit(X_train_clf, y_train_clf)
y_pred_adb = adb_clf.predict(X_test_clf)
print('AdaBoost (clf) accuracy:', accuracy_score(y_test_clf, y_pred_adb))

# GradientBoosting (classification)
gb_clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_clf.fit(X_train_clf, y_train_clf)
y_pred_gb = gb_clf.predict(X_test_clf)
print('GradientBoosting (clf) accuracy:', accuracy_score(y_test_clf, y_pred_gb))

# Boosting for regression
adb_reg = AdaBoostRegressor(n_estimators=100, random_state=42)
adb_reg.fit(X_train_reg, y_train_reg)
y_pred_adb_reg = adb_reg.predict(X_test_reg)
print('AdaBoost (reg) RMSE:', mean_squared_error(y_test_reg, y_pred_adb_reg))

gb_reg = GradientBoostingRegressor(n_estimators=100, random_state=42)
gb_reg.fit(X_train_reg, y_train_reg)
y_pred_gb_reg = gb_reg.predict(X_test_reg)
print('GradientBoosting (reg) RMSE:', mean_squared_error(y_test_reg, y_pred_gb_reg))




# XGBoost
'''
XGBoost often yields strong performance. If not installed, uncomment the pip install line in the setup cell.
'''
if has_xgb:
    xgb_clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_clf.fit(X_train_clf, y_train_clf)
    print('XGBoost (clf) accuracy:', accuracy_score(y_test_clf, xgb_clf.predict(X_test_clf)))

    xgb_reg = xgb.XGBRegressor(random_state=42)
    xgb_reg.fit(X_train_reg, y_train_reg)
    print('XGBoost (reg) RMSE:', mean_squared_error(y_test_reg, xgb_reg.predict(X_test_reg)))
else:
    print('xgboost not installed in this environment. You can install it with `pip install xgboost`.')





# Stacking
'''
Concept (short): Train several base models (diverse), collect their predictions, and train a meta-learner on those predictions.
We'll create a stacking classifier and regressor with a few diverse base learners.
'''
estimators_clf = [
    ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
    ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42)),
    ('dt', DecisionTreeClassifier(max_depth=4, random_state=42))
]

stack_clf = StackingClassifier(estimators=estimators_clf, final_estimator=LogisticRegression(), cv=5, passthrough=False)
stack_clf.fit(X_train_clf, y_train_clf)
y_pred_stack = stack_clf.predict(X_test_clf)
print('Stacking (clf) accuracy:', accuracy_score(y_test_clf, y_pred_stack))

# Stacking regressor
estimators_reg = [
    ('rf', RandomForestRegressor(n_estimators=50, random_state=42)),
    ('gb', GradientBoostingRegressor(n_estimators=50, random_state=42)),
    ('dt', DecisionTreeRegressor(max_depth=6, random_state=42))
]

stack_reg = StackingRegressor(estimators=estimators_reg, final_estimator=LinearRegression(), cv=5, passthrough=False)
stack_reg.fit(X_train_reg, y_train_reg)
y_pred_stack_reg = stack_reg.predict(X_test_reg)
print('Stacking (reg) RMSE:', mean_squared_error(y_test_reg, y_pred_stack_reg))





# Comparison table
results = {
    'model': ['DecisionTree_clf','RandomForest_clf','AdaBoost_clf','GradientBoost_clf','Stacking_clf'],
    'accuracy': [
        accuracy_score(y_test_clf, y_pred_dt),
        accuracy_score(y_test_clf, y_pred_rf),
        accuracy_score(y_test_clf, y_pred_adb),
        accuracy_score(y_test_clf, y_pred_gb),
        accuracy_score(y_test_clf, y_pred_stack)
    ]
}

results_reg = {
    'model': ['DecisionTree_reg','RandomForest_reg','AdaBoost_reg','GradientBoost_reg','Stacking_reg'],
    'rmse': [
        mean_squared_error(y_test_reg, y_pred_dt_reg),
        mean_squared_error(y_test_reg, y_pred_rf_reg),
        mean_squared_error(y_test_reg, y_pred_adb_reg),
        mean_squared_error(y_test_reg, y_pred_gb_reg),
        mean_squared_error(y_test_reg, y_pred_stack_reg)
    ]
}


print('\n\nClassification results:')
print(pd.DataFrame(results).round(4))

print('\nRegression results:')
print(pd.DataFrame(results_reg).round(4))




plt.show()
