"""
==============================================================================
TRAIN_MODEL.PY - Machine Learning Model Training & Evaluation Script
==============================================================================
This script handles the entire training pipeline:
1. Creating a realistic synthetic dataset (200 students).
2. Performing clean data preprocessing (duplicate removal, missing value audits).
3. Conducting Exploratory Data Analysis (EDA) and saving 5 high-quality charts.
4. Splitting the data into training (80%) and testing (20%) partitions.
5. Training a Multivariate Linear Regression model.
6. Generating system performance metrics (R2, MAE, MSE, RMSE).
7. Serializing the final model into a Pickle binary file (.pkl) for application use.

Author: Experienced ML & Streamlit Developer
Target: Student Marks Prediction Project
==============================================================================
"""

# Importing the operating system module to create directories safely
import os
# Importing Pickle to serialize and save our trained model to a binary file
import pickle

# Importing core mathematical and array manipulation libraries
import numpy as np
# Importing Pandas for loaded data analysis, structural DataFrames, and CSV handling
import pandas as pd
# Importing primary visualization modules from Matplotlib
import matplotlib.pyplot as plt

# Importing scikit-learn's linear model for Linear Regression
from sklearn.linear_model import LinearRegression
# Importing evaluation functions from the scikit-learn metrics module
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# Importing train_test_split to segment our dataset into train and test chunks
from sklearn.model_selection import train_test_split

# ==============================================================================
# STEP 1: REALISTIC DATASET GENERATION
# ==============================================================================
print("🤖 Starting Step 1: Data Generation...")

# Setting seed to make all random calculations 100% stable and reproducible
np.random.seed(42)

# Generating exactly 200 individual sample records
num_students = 200

# Generating study hours: uniform spread ranging from 1.5 hours to 10.0 hours daily
study_hours = np.round(np.random.uniform(1.5, 10.0, num_students), 1)

# Generating attendance: uniform spread ranging from 60% to 100%
attendance = np.random.randint(60, 101, num_students)

# Generating previous exam scores: uniform integers ranging between 40 and 100 marks
previous_marks = np.random.randint(40, 101, num_students)

# Generating assignments completed: uniform counts ranging between 1 and 10
assignments_completed = np.random.randint(1, 11, num_students)

# Generating realistic normal noise to simulate classroom randomness (mean=0, std=1.5)
noise = np.random.normal(0, 1.5, num_students)

# Math Formulation (Weight coefficients matching a real academic bias):
# Base intercept of 12 marks
# + 2.7 points per hour of daily study
# + 0.16 points per attendance percentage point
# + 0.40 points per previous mark point
# + 1.3 points per assignment submitted
# + Random Gaussian Noise
final_marks = 12.0 + (study_hours * 2.7) + (attendance * 0.16) + (previous_marks * 0.40) + (assignments_completed * 1.3) + noise

# Clamping values to make sure final scores sit strictly inside standard 30 to 100 range
final_marks = np.clip(final_marks, 30.0, 100.0)
# Rounding final scores to one decimal point to keep data neat
final_marks = np.round(final_marks, 1)

# Formatting unique identifiers for each student record (e.g. STD001 to STD200)
student_ids = [f"STD{str(i).zfill(3)}" for i in range(1, num_students + 1)]

# Packaging individual column arrays into a tabular dictionary
data_dict = {
    "Student_ID": student_ids,
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Previous_Marks": previous_marks,
    "Assignments_Completed": assignments_completed,
    "Final_Marks": final_marks
}

# Converting our packed dictionary into a structural Pandas DataFrame
df = pd.DataFrame(data_dict)

# Ensuring output directories exist prior to saving files
os.makedirs("dataset", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)

# Exporting the generated DataFrame to a standardized CSV text file
csv_filepath = "dataset/student_marks.csv"
df.to_csv(csv_filepath, index=False)
print(f"✅ Dataset successfully created with {len(df)} rows at '{csv_filepath}'!")


# ==============================================================================
# STEP 2: DATA PREPROCESSING
# ==============================================================================
print("\n🧹 Starting Step 2: Data Preprocessing...")

# Loading the CSV from disk into memory
data = pd.read_csv(csv_filepath)

# Printing the dimensional shape of the loaded dataframe
print(f"📋 Dimensions of dataset: {data.shape[0]} rows, {data.shape[1]} columns")

# Inspecting dataset for null or missing values across each columns
missing_values = data.isnull().sum()
print("🔍 Missing Values Check:\n", missing_values)

# Inspecting dataset for duplicate rows and recording their count
duplicate_count = data.duplicated().sum()
print(f"🔍 Duplicate Rows Count: {duplicate_count}")

# Safely purging any duplicates from the dataframe to preserve training integrity
data = data.drop_duplicates()

# Displaying basic descriptive mathematical statistics for our features
print("\n📈 Dataset Numerical Statistics Summary:")
print(data.describe())


# ==============================================================================
# STEP 3: EXPLORATORY DATA ANALYSIS (SAVING MATPLOTLIB IMAGES)
# ==============================================================================
print("\n📊 Starting Step 3: Generating Visualizations (Matplotlib)...")

# Chart 1: Histogram displaying distribution of Final Exam Marks
plt.figure(figsize=(7, 4.5))
# Plotting histogram with 15 segments, stylish teal coloring, and black borders
plt.hist(data['Final_Marks'], bins=15, color='#0f766e', edgecolor='black', alpha=0.85)
plt.title('Distribution of Final Marks', fontsize=12, fontweight='bold', pad=10)
plt.xlabel('Final Marks Scored', fontsize=10)
plt.ylabel('Student Count (Frequency)', fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('images/marks_distribution.png', dpi=150)
plt.close()
print("🖼️ Chart 1: Saved 'marks_distribution.png' (Histogram)")

# Chart 2: Scatter Plot mapping Study Hours against final marks scored
plt.figure(figsize=(7, 4.5))
# Plotting study hours on x-axis, marks on y-axis with royal blue circles
plt.scatter(data['Study_Hours'], data['Final_Marks'], color='#1d4ed8', alpha=0.7, edgecolors='none', s=45)
# Superimposing a red trendline (line of best fit) using standard polynomial fitting
m, c = np.polyfit(data['Study_Hours'], data['Final_Marks'], 1)
plt.plot(data['Study_Hours'], m*data['Study_Hours'] + c, color='#ef4444', linewidth=2, label='Trend Line')
plt.title('Study Hours vs Final Marks', fontsize=12, fontweight='bold', pad=10)
plt.xlabel('Daily Study Hours', fontsize=10)
plt.ylabel('Final Marks Scored', fontsize=10)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('images/study_hours_vs_marks.png', dpi=150)
plt.close()
print("🖼️ Chart 2: Saved 'study_hours_vs_marks.png' (Scatter Plot with Trendline)")

# Chart 3: Bar Chart depicting Average Exam Grades by Assignments Completed
plt.figure(figsize=(7, 4.5))
# Grouping dataset by completed assignments count and calculating mean final marks
avg_marks_by_assignments = data.groupby('Assignments_Completed')['Final_Marks'].mean()
# Generating bar chart using a beautiful deep orange/amber palette
plt.bar(avg_marks_by_assignments.index, avg_marks_by_assignments.values, color='#d97706', edgecolor='black', width=0.7, alpha=0.85)
plt.title('Average Final Marks by Assignments Completed', fontsize=12, fontweight='bold', pad=10)
plt.xlabel('Assignments Completed (Count)', fontsize=10)
plt.ylabel('Average Final Marks Scored', fontsize=10)
plt.xticks(avg_marks_by_assignments.index)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('images/assignments_vs_average_marks.png', dpi=150)
plt.close()
print("🖼️ Chart 3: Saved 'assignments_vs_average_marks.png' (Bar Chart)")

# Chart 4: Correlation Heatmap using Pandas and Matplotlib
plt.figure(figsize=(7.5, 5))
# Computing Pearson correlation matrix between all numeric features
corr_matrix = data.drop(columns=['Student_ID']).corr()
# Displaying the matrix as an image with colorbar
cax = plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(cax)
# Defining axis tick ticks and labels
ticks = np.arange(len(corr_matrix.columns))
plt.xticks(ticks, corr_matrix.columns, rotation=35, ha='right', fontsize=9)
plt.yticks(ticks, corr_matrix.columns, fontsize=9)
# Annotating correlation value coefficients inside each visual square
for i in range(len(corr_matrix.columns)):
    for j in range(len(corr_matrix.columns)):
        val = corr_matrix.iloc[i, j]
        plt.text(j, i, f"{val:.2f}", ha='center', va='center', 
                 color='white' if abs(val) > 0.5 else 'black', fontweight='semibold')
plt.title('Feature Correlation Matrix Heatmap', fontsize=12, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('images/correlation_heatmap.png', dpi=150)
plt.close()
print("🖼️ Chart 4: Saved 'correlation_heatmap.png' (Heatmap Matrix)")

# Chart 5: Box Plot showcasing Final Marks grouped by Attendance brackets
plt.figure(figsize=(7, 4.5))
# Grouping attendance into 4 clean categorical academic brackets
def categorize_attendance(pct):
    if pct >= 90: return '90%+'
    elif pct >= 80: return '80-89%'
    elif pct >= 70: return '70-79%'
    else: return '<70%'

# Creating a temporary column inside the dataframe for categorized brackets
data['Attendance_Category'] = data['Attendance'].apply(categorize_attendance)
# Specifying a strict order for displaying brackets
categories_order = ['<70%', '70-79%', '80-89%', '90%+']
# Packaging grouped marks arrays into a list
box_data = [data[data['Attendance_Category'] == cat]['Final_Marks'].values for cat in categories_order]
# Plotting box plot using custom visual properties
bp = plt.boxplot(box_data, patch_artist=True, tick_labels=categories_order)
# Coloring boxes purple
for box in bp['boxes']:
    box.set(facecolor='#7c3aed', color='black', alpha=0.8)
for median in bp['medians']:
    median.set(color='red', linewidth=2)
plt.title('Final Marks Distribution by Attendance Bracket', fontsize=12, fontweight='bold', pad=10)
plt.xlabel('Attendance Bracket', fontsize=10)
plt.ylabel('Final Marks Scored', fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('images/marks_by_attendance.png', dpi=150)
plt.close()
# Dropping the temporary column to keep DataFrame pure
data = data.drop(columns=['Attendance_Category'])
print("🖼️ Chart 5: Saved 'marks_by_attendance.png' (Box Plot)")


# ==============================================================================
# STEP 4: MACHINE LEARNING MODEL TRAINING
# ==============================================================================
print("\n🎓 Starting Step 4: Machine Learning Model Building...")

# Separating independent features (X) from dependent target variable (Y)
# Dropping the non-numeric IDs and target column to isolate predictive features
X = data.drop(columns=['Student_ID', 'Final_Marks'])
# Isolating only the final marks as the target label
Y = data['Final_Marks']

# Splitting dataset: 80% used to train model parameters, 20% reserved for testing
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

print(f"📊 Training Partition Size: {X_train.shape[0]} samples")
print(f"📊 Testing Partition Size: {X_test.shape[0]} samples")

# Initializing standard Ordinary Least Squares Linear Regression model instance
model = LinearRegression()

# Training (fitting) model using our designated training arrays
model.fit(X_train, Y_train)
print("✅ Linear Regression Model successfully trained on historical data!")


# ==============================================================================
# STEP 5: MODEL EVALUATION
# ==============================================================================
print("\n📝 Starting Step 5: Model Evaluation...")

# Predicting marks on our unseen test features to evaluate model capability
Y_pred = model.predict(X_test)

# Calculating coefficient of determination R2 (measures predictive strength)
r2 = r2_score(Y_test, Y_pred)

# Calculating Mean Absolute Error (MAE - average distance from true values)
mae = mean_absolute_error(Y_test, Y_pred)

# Calculating Mean Squared Error (MSE - squared penalty error score)
mse = mean_squared_error(Y_test, Y_pred)

# Calculating Root Mean Squared Error (RMSE - standard deviation of errors)
rmse = np.sqrt(mse)

# Printing detailed evaluation analytics to stdout
print(f"🏆 R-Squared (R²): {r2:.4f} (Coefficients explain {r2*100:.2f}% of target variance)")
print(f"🏆 Mean Absolute Error (MAE): {mae:.4f} marks")
print(f"🏆 Mean Squared Error (MSE): {mse:.4f} marks^2")
print(f"🏆 Root Mean Squared Error (RMSE): {rmse:.4f} marks")

# Printing learned mathematical coefficients for scientific logging
print("\n📌 Model Equation Coefficients:")
print(f"   - Constant Intercept (C): {model.intercept_:.4f}")
print(f"   - Study Hours Coefficient: {model.coef_[0]:.4f}")
print(f"   - Attendance Coefficient: {model.coef_[1]:.4f}")
print(f"   - Previous Marks Coefficient: {model.coef_[2]:.4f}")
print(f"   - Assignments Completed Coefficient: {model.coef_[3]:.4f}")


# ==============================================================================
# STEP 6: SAVE MODEL USING PICKLE
# ==============================================================================
print("\n💾 Starting Step 6: Serializing and Exporting Trained Model...")

# Defining target binary save location
model_filename = "models/marks_model.pkl"

# Opening a write-binary file pointer and exporting our scikit-learn model object
with open(model_filename, "wb") as model_file:
    pickle.dump(model, model_file)

print(f"🎉 Model saved successfully at '{model_filename}'!")
print("==============================================================================")
print("👍 Model training and visualization creation pipeline complete!")
print("==============================================================================")
