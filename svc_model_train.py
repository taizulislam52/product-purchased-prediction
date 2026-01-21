import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer

from sklearn.svm import SVC

from sklearn.metrics import classification_report, precision_score, recall_score, accuracy_score, confusion_matrix, f1_score


df = pd.read_csv('Social_Network_Ads.csv')
print(df.head())

# Drop user id
if 'User ID' in df.columns:
  df.drop(columns=['User ID'], inplace=True)
  
  
# Removed outlier of numerical values
num_cols = df.select_dtypes(exclude='object').columns.to_list()
for col in num_cols:
    Q1 = np.nanpercentile(df[col], 25.0)
    Q3 = np.nanpercentile(df[col], 75.0)
    IQR = Q3 - Q1
    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR
    median_value = df[col].median()
    df.loc[(df[col] < lower_fence) | (df[col] > upper_fence), col] = median_value
    

# Train test split
target = 'Purchased'
X = df.drop(columns=[target], axis=1)
y = df[target]


# Column split
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns


# Preprocessing
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('sqrt', FunctionTransformer(np.sqrt)),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, numeric_features),
    ('cat', cat_transformer, categorical_features)
])

# SVC Model
svc_model = SVC(C=1, gamma=1.0, class_weight='balanced', kernel = 'rbf', random_state=0)


# Pipe line
svc_pipe = Pipeline([
        ('preprosessor', preprocessor),
        ('model', svc_model)
    ])


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size = 0.2,
    random_state=42,
    stratify=y
)

# Fit the model
svc_pipe.fit(X_train, y_train)


# Evaluation metrics
y_pred = svc_pipe.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)


print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 score:", f1)
print()

# Classification report
print('Classification Report\n')
print(classification_report(y_test, y_pred))

# Confusion matrix
print('Confusion Matrix\n')
print(confusion_matrix(y_test, y_pred))
print('\n')


# Save model

with open("social_newtork_ads_svc_pipeline.pkl", "wb") as f:
    pickle.dump(svc_pipe, f)

print("SVC pipeline saved")