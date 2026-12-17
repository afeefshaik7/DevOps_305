import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("dataset/Student_Performance.csv")
print("First 5 Rows:\n")
print(df.head())
print("\nDataset Information:\n")
df.info()
print("\nMissing Values:\n")
print(df.isnull().sum())

# -------------------------------
# Convert Categorical Data
# -------------------------------
df["Extracurricular Activities"] = df["Extracurricular Activities"].map({
    "Yes": 1,
    "No": 0
})

# -------------------------------
# Correlation Heatmap
# -------------------------------
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("output_images/correlation_heatmap.png")
plt.show()
plt.close()

# -------------------------------
# Histogram
# -------------------------------
plt.figure(figsize=(6, 4))
plt.hist(df["Performance Index"], bins=10)
plt.title("Performance Index Histogram")
plt.xlabel("Performance Index")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("output_images/histogram.png")
plt.show()
plt.close()

# -------------------------------
# Scatter Plot
# -------------------------------
plt.figure(figsize=(6, 4))
plt.scatter(df["Hours Studied"], df["Performance Index"])
plt.title("Hours Studied vs Performance Index")
plt.xlabel("Hours Studied")
plt.ylabel("Performance Index")
plt.tight_layout()
plt.savefig("output_images/scatter_plot.png")
plt.show()
plt.close()

# -------------------------------
# Box Plot
# -------------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(y=df["Performance Index"])
plt.title("Performance Index Box Plot")
plt.tight_layout()
plt.savefig("output_images/box_plot.png")
plt.show()
plt.close()

# -------------------------------
# Select Features and Target
# -------------------------------
X = df.drop("Performance Index", axis=1)
y = df["Performance Index"]

# -------------------------------
# Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# -------------------------------
# Train Model
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------
# Predictions
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# Evaluation
# -------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("----------------------------")
print("MAE      :", round(mae, 4))
print("MSE      :", round(mse, 4))
print("RMSE     :", round(rmse, 4))
print("R² Score :", round(r2, 4))

# -------------------------------
# Model Coefficients
# -------------------------------
print("\nIntercept:")
print(model.intercept_)

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nFeature Coefficients:")
print(coefficients)

# -------------------------------
# Actual vs Predicted Plot
# -------------------------------
plt.figure(figsize=(6, 4))
plt.scatter(y_test, y_pred)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.xlabel("Actual Performance Index")
plt.ylabel("Predicted Performance Index")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.savefig("output_images/actual_vs_predicted.png")
plt.show()
plt.close()

# -------------------------------
# Predict New Student
# -------------------------------
print("\nEnter Student Details")

hours = float(input("Hours Studied: "))
previous = float(input("Previous Scores: "))

while True:
    extra = input("Extracurricular Activities (Yes/No): ").strip().lower()

    if extra == "yes":
        extra = 1
        break
    elif extra == "no":
        extra = 0
        break
    else:
        print("Please enter Yes or No.")

sleep = float(input("Sleep Hours: "))
papers = float(input("Sample Question Papers Practiced: "))

new_student = pd.DataFrame({
    "Hours Studied": [hours],
    "Previous Scores": [previous],
    "Extracurricular Activities": [extra],
    "Sleep Hours": [sleep],
    "Sample Question Papers Practiced": [papers]
})

prediction = model.predict(new_student)

print("\nPredicted Performance Index:", round(prediction[0], 2))