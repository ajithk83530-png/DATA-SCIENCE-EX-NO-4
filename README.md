# EXNO:4-DS
# AIM:
To read the given data and perform Feature Scaling and Feature Selection process and save the
data to a file.

# ALGORITHM:
STEP 1:Read the given Data.

STEP 2:Clean the Data Set using Data Cleaning Process.

STEP 3:Apply Feature Scaling for the feature in the data set.

STEP 4:Apply Feature Selection for the feature in the data set.

STEP 5:Save the data to the file.

# FEATURE SCALING:
1. Standard Scaler: It is also called Z-score normalization. It calculates the z-score of each value and replaces the value with the calculated Z-score. The features are then rescaled with x̄ =0 and σ=1

2. MinMaxScaler: It is also referred to as Normalization. The features are scaled between 0 and 1. Here, the mean value remains same as in Standardization, that is,0.

3. Maximum absolute scaling: Maximum absolute scaling scales the data to its maximum value; that is,it divides every observation by the maximum value of the variable.The result of the preceding transformation is a distribution in which the values vary approximately within the range of -1 to 1.

4. RobustScaler: RobustScaler transforms the feature vector by subtracting the median and then dividing by the interquartile range (75% value — 25% value).

# FEATURE SELECTION:
Feature selection is to find the best set of features that allows one to build useful models. Selecting the best features helps the model to perform well.

The feature selection techniques used are:

1.Filter Method

2.Wrapper Method

3.Embedded Method

# CODING AND OUTPUT:
```
# Step 1: Import Libraries

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import SelectKBest, chi2, f_classif, RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression


# ------------------------------
# Feature Scaling using BMI.csv
# ------------------------------

df = pd.read_csv("bmi.csv")

# Handle missing values
df = df.dropna()

# Standard Scaling
df_std = df.copy()
sc = StandardScaler()
df_std[['Height', 'Weight']] = sc.fit_transform(df_std[['Height', 'Weight']])

# Min-Max Scaling
df_minmax = df.copy()
scaler = MinMaxScaler()
df_minmax[['Height', 'Weight']] = scaler.fit_transform(df_minmax[['Height', 'Weight']])

# Max Abs Scaling
df_maxabs = df.copy()
scaler = MaxAbsScaler()
df_maxabs[['Height', 'Weight']] = scaler.fit_transform(df_maxabs[['Height', 'Weight']])

# Robust Scaling
df_robust = df.copy()
scaler = RobustScaler()
df_robust[['Height', 'Weight']] = scaler.fit_transform(df_robust[['Height', 'Weight']])

print("Standard Scaling:")
print(df_std.head())

print("\nMin-Max Scaling:")
print(df_minmax.head())

print("\nMax Abs Scaling:")
print(df_maxabs.head())

print("\nRobust Scaling:")
print(df_robust.head())


# ------------------------------
# Feature Selection using income.csv
# ------------------------------

df = pd.read_csv("income(1) (1).csv")

# Handle missing values
df = df.dropna()

# Encode categorical variables
categorical_columns = ['JobType', 'EdType', 'maritalstatus', 'occupation',
                       'relationship', 'race', 'gender', 'nativecountry']

df[categorical_columns] = df[categorical_columns].astype('category').apply(lambda x: x.cat.codes)

# Encode target variable
le = LabelEncoder()
df['SalStat'] = le.fit_transform(df['SalStat'])

# Separate target and features
X = df.drop(columns=['SalStat'])
y = df['SalStat']


# ------------------------------
# Filter Method: Chi-Square
# ------------------------------

selector_chi2 = SelectKBest(score_func=chi2, k=6)
X_chi2 = selector_chi2.fit_transform(X, y)
selected_features_chi2 = X.columns[selector_chi2.get_support()]

print("\nChi-Square Selected:", list(selected_features_chi2))


# ------------------------------
# Filter Method: ANOVA
# ------------------------------

selector_anova = SelectKBest(score_func=f_classif, k=5)
X_anova = selector_anova.fit_transform(X, y)
selected_features_anova = X.columns[selector_anova.get_support()]

print("\nANOVA Selected:", list(selected_features_anova))


# ------------------------------
# Filter Method: Fisher Score
# ------------------------------

!pip install -q skfeature-chappers

from skfeature.function.similarity_based import fisher_score

scores = fisher_score.fisher_score(X.to_numpy(), y.to_numpy())
ranked_features = np.argsort(scores)[::-1]
top_features = X.columns[ranked_features[:5]]

print("\nFisher Score Selected:", list(top_features))


# ------------------------------
# Wrapper Method: RFE
# ------------------------------

logreg = LogisticRegression(max_iter=1000)
rfe = RFE(estimator=logreg, n_features_to_select=6)
rfe.fit(X, y)

selected_features_rfe = X.columns[rfe.support_]

print("\nRFE Selected:", list(selected_features_rfe))


# ------------------------------
# Embedded Method: SelectFromModel
# ------------------------------

rf = RandomForestClassifier(n_estimators=100, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

rf.fit(X_train, y_train)

selector = SelectFromModel(rf, threshold="mean")
selector.fit(X_train, y_train)

selected_features_embedded = X.columns[selector.get_support()]

print("\nEmbedded Method Selected:", list(selected_features_embedded))


# ------------------------------
# Accuracy using Embedded features
# ------------------------------

X_train_sel = selector.transform(X_train)
X_test_sel = selector.transform(X_test)

rf.fit(X_train_sel, y_train)

y_pred = rf.predict(X_test_sel)

print("\nModel accuracy (Embedded):", accuracy_score(y_test, y_pred))


# ------------------------------
# Save Processed Data
# ------------------------------

df_std.to_csv("Standard_Scaled.csv", index=False)
df_minmax.to_csv("MinMax_Scaled.csv", index=False)
df_maxabs.to_csv("MaxAbs_Scaled.csv", index=False)
df_robust.to_csv("Robust_Scaled.csv", index=False)

print("\nFeature Scaling and Feature Selection Completed Successfully!")
```
<img width="598" height="490" alt="Screenshot 2026-11-25 155629" src="https://github.com/user-attachments/assets/d7f29234-7b40-4d50-b783-f2ffc61e5a40" />

# RESULT:
      Thus successfully verified
