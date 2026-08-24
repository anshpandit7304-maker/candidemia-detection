import os
import shutil
import numpy as np
import warnings

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils import class_weight
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing import image

# ===============================
# STEP 1: Dataset Split Function
# ===============================
def split_data(source_dir, base_dir, train_size=0.7, val_size=0.15, test_size=0.15):
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)
    os.makedirs(base_dir)

    for cls in os.listdir(source_dir):
        cls_path = os.path.join(source_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        images = os.listdir(cls_path)
        np.random.shuffle(images)

        n_total = len(images)
        n_train = int(train_size * n_total)
        n_val = int(val_size * n_total)

        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:]
        }

        for split, files in splits.items():
            split_dir = os.path.join(base_dir, split, cls)
            os.makedirs(split_dir, exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(cls_path, f), os.path.join(split_dir, f))

# ===============================
# STEP 2: Prepare Data
# ===============================
source_dir = "dataset"   # folder containing fungus_diseases & normal_skin
base_dir = "dataset_split"
split_data(source_dir, base_dir)

train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")
test_dir = os.path.join(base_dir, "test")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(128, 128),
    batch_size=16,
    class_mode='binary'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(128, 128),
    batch_size=16,
    class_mode='binary'
)

print("✅ Classes:", train_generator.class_indices)

# ===============================
# STEP 3: Build Transfer Learning Model
# ===============================
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(128, 128, 3))
base_model.trainable = False  # Freeze feature extractor

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(128, activation="relu")(x)
preds = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=preds)

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# ===============================
# STEP 4: Handle Class Imbalance
# ===============================
class_weights = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights = dict(enumerate(class_weights))
print("✅ Class Weights:", class_weights)

# ===============================
# STEP 5: Train Model
# ===============================
history = model.fit(
    train_generator,
    epochs=15,
    validation_data=val_generator,
    class_weight=class_weights
)

model.save("candidemia_model.keras")
print("✅ Model trained and saved!")

# ===============================
# STEP 6: Prediction Function
# ===============================
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    class_labels = list(train_generator.class_indices.keys())

    if prediction > 0.5:
        label = class_labels[1]
        confidence = prediction * 100
    else:
        label = class_labels[0]
        confidence = (1 - prediction) * 100

    print(f"Prediction: {label} (Confidence: {confidence:.2f}%)")

# Example:
# predict_image("dataset/fungus_diseases/sample1.jpg")
# predict_image("user_upload.jpeg")


###################Integrating 2nd part ----------------------------

# Simple Candedemia disease prediction model (Regression model).

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

df = pd.read_csv("candidemia_dataset.csv")   # Read one cv file.

# To read multiple files present in the "data" folder --
'''
path = "data"   # folder name
files = os.listdir(path)   # list all files in folder

dataframes = []

for file in files:
    if file.endswith(".csv"):   # only CSV files

        df = pd.read_csv(os.path.join(path, file))   
        # explaination of above line --
        # path = "data"
        # file = "sales.csv"
        # os.path.join(path, file) → "data/sales.csv"

        dataframes.append(df)    # To insert 

# Now dataframes is a list of DataFrames
print(len(dataframes))  # how many CSVs loaded
print(dataframes[0].head())  # first dataframe
'''
# To print the data of our file --
'''
print(df.head(10))    # By default it gives just 5 values, if we do not specify 10 values, from the dataset.
print(df.tail())    # By default it gives last 5 values, from the dataset.
'''
# Basic info about the Dataset --
'''
print(df.shape)      # It gives (number_of_columns, number_of_rows) of the dataset.
print(df.info())   # To get some basic info about the dataset such as count, datatype, memory usage..
print(df.describe())  # To get count, mean, min, max, std for each column in the data.
'''

# Visulaisations, Grapshs on that data (To check whether the data is linear or quadratic or other for the analysis of the data) --
'''

'''

# Preparing the data for machine learining Algorithms -- Our data should be clean i.e. it should not contain any missing values. For this we, insert the mean value in place of that missing value and create a new dataframe.

# print(df.isnull().sum())   # This gives number of mising values for each Column
# print(df.mean())  # To get the mean value for each comunn.
df2 = df.fillna(df.mean())  # To fill that missing value space with the mean value of that column, inside a new datafrme "df2"
                            # This df2 has clean data i.e. no missing values.

# When we load a dataset, it has features (Independent variables, capital X, matrix) and Target (the thing we want to predict, small y, vector) i.e. Candedemia. Drop all the columns which are not used for the prediction like "candedemia_infection" column itself cannot be used for the prediction.

# axis=1 → drop column(s), axis=0 → drop row(s)

X = df2.drop(["candidemia"], axis=1)
y = df2["candidemia"]

# Using the Dataset for training and testing --
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

'''
X_train → 80% of X (features for training).
X_test → 20% of X (features for testing).
y_train → 80% of y (labels for training).
y_test → 20% of y (labels for testing).

# train_test_split shuffles the data before splitting, so the test set is not just the last 20%.
# Training set: The bigger, the better (because the model learns patterns from it).
# Test set: Used after training to evaluate performance on unseen data.

# We split the data into training and testing to avoid overfitting (model memorizing the dataset). Otherwise the model will not be able to predict for new values.

Common ratios people use --
# 80% train / 20% test → most common (default in train_test_split)
# 70% train / 30% test → if dataset is large
# 90% train / 10% test → if dataset is small and you want to give model more data to learn

random_state=42 : Ensures the split is always the same each time you run it.
'''
# Selecting a model and training that model -- 
'''
Supervised learning (Labeled data) --

a) Classification (output = category/label) : Yes/No, Male/Female, Disease/No Disease, spam/not spam.

    1. Logistic Regression : Most simple baseline model, A baseline model is the simplest possible model you build at the start of a project. It gives you a reference point (benchmark) to compare more complex models against.

    2. Random Forest : Widely used, Often performs better than Logistic Regression, reduces overfitting. It combines many decision trees into a forest, A single decision tree often memorizes (overfits). Random Forest builds many trees on different random samples and features to makes results more general.

    3. XGBoost/LightGBM : More efficient than Random forest, High Accuracy, Handles complex nonlinear relationships.

    4. Neural Networks (CNN) : More efficient for complex data i.e. images, text (NLP), Audio. When we have big data qand high Complexity.

b) Regression (output = continuous value) : Predicting Price, temperature, marks.

    1. Linear Regression : When the data have a linear relationship like more number of hrs will give more marks.

    2. Random Forest Regressor : Reression version of Random Forest.

    3. XGBoost : Regression version.

    4. Neural Networks : Used for complex nonlinear problems (time-series, sensor data, deep tabular modeling), Requires more data.

Unsupervised Learning (no labels)
Reinforcement Learning (learn by trial & error)
Deep Learning Models (special cases) like CNN (face recognition, X-ray analysis), RNN (stock prediction).
'''
# Linear Regresion Model (Tries to fit the data points on a straight line)
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

# Random Forest Regressor model (It build many decision trees and averages their result)
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42) 
rf_reg.fit(X_train, y_train)
 
# XGBoost model (It works by building trees sequentially , where each new tree fixes the mistakes of the previous one)
xgb_reg = XGBRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=6,
    subsample=0.8, colsample_bytree=0.8, random_state=42
)
xgb_reg.fit(X_train, y_train)

'''
n_estimators : number of decision trees in the forest. More trees gives better accuracy (reduces variance), but training is slower.
learning_rate : How much each new tree contributes to the final model. Small values (0.01 - 0.1) make learning slower but more accurate.
max_depth : Max depth of each tree. Controls how complex each tree can be. Higher depth captures more interactions, but risk of overfitting.
subsample : Uses 80% of training data per tree (randomly). Prevents overfitting by adding randomness.
colsample_bytree : Uses only 80% of features for each tree.
'''
# # Taking the input data of the patient as per the dataset --
# print("Enter the new patient data:")

# new_patient = {}    # Empty dictionary for patient values.
# for col in X_train.columns:
#     value = float(input(f"{col}: "))
#     new_patient[col] = value     # Entering data in the dictionary.
'''
Working of this above loop --

for col in X_train.columns:
→ Loops through each column name one by one.
So, in the first loop, col = "age",
second loop, col = "sex",
third loop, col = "icu_stay_length", … and so on.
'''
# Converts the dictionary into a pandas DataFrame, because ML models in sklearn expect data in DataFrame or array form. Then we can pass "patient_df" to our trained model for prediction.
# patient_df = pd.DataFrame([new_patient])

# # Predicting Probabilities using different models --
# prob_lin = np.clip(lin_reg.predict(patient_df), 0, 1)[0]   # linear regression can also give values outside 0-1, so we have specified (0, 1)

# # Random forest and XGBoost gives values between 0-1. These are the chances of the disease in the patient.
# prob_rf = rf_reg.predict(patient_df)[0]
# prob_xgb = np.clip(xgb_reg.predict(patient_df)[0], 0, 1)    # To ensure that it never gives negative values.


# Showing the results --
# print("\nPredicted Probability of Candidemia:")
# print(f"Linear Regression : {prob_lin * 100 : .3f}%")
# print(f"Random Forest     : {prob_rf * 100 : .3f}%")
# print(f"XGBoost           : {prob_xgb * 100 : .3f}%")