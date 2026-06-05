from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd

# STEP 1: Load the Dataset

print("\nSTEP 1: LOAD DATASET\n")

iris = load_iris()

df = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

print(df.head())

# STEP 2: Explore the Dataset

print("\nSTEP 2: DATA EXPLORATION\n")

print("Class Distribution:\n")
print(df["species"].value_counts())

print("\nSummary Statistics:\n")
print(df.describe())

# STEP 3: Feature Scaling

print("\nSTEP 3: FEATURE SCALING\n")

X = iris.data
y = iris.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

scaled_df = pd.DataFrame(
    X_scaled,
    columns=iris.feature_names
)

print("First 5 Rows of Scaled Features:\n")
print(scaled_df.head())

# STEP 4: Train-Test Split

print("\nSTEP 4: TRAIN / TEST SPLIT\n")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

print("Training Features Shape:", X_train.shape)
print("Training Labels Shape:  ", y_train.shape)
print("Testing Features Shape: ", X_test.shape)
print("Testing Labels Shape:   ", y_test.shape)

# STEP 5: Train the Model

print("\nSTEP 5: MODEL TRAINING \n")

model = KNeighborsClassifier(n_neighbors=3)

model.fit(X_train, y_train)

print("Model trained successfully.")

predictions = model.predict(X_test)

print("\nActual Classes:")
print(y_test)

print("\nPredicted Classes:")
print(predictions)

# STEP 6: Evaluate the Model

print("\nSTEP 6: MODEL EVALUATION \n")

matrix = confusion_matrix(y_test, predictions)

print("Confusion Matrix:\n")
print(matrix)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    )
)

print("\nProject Completed Successfully.")