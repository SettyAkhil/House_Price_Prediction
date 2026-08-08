# 🏠 House Price Prediction

A Machine Learning web application that predicts house prices based on property characteristics using **Linear Regression, Ridge Regression, and Lasso Regression**.

The final application uses **Lasso Regression** and is deployed through a Flask web interface where users can enter important property details and receive an estimated house price.

---

## 🌐 Live Demo

🚀 **[Try the House Price Prediction App](https://house-price-prediction-six-virid.vercel.app/)**

## 📌 Project Overview

House prices depend on multiple factors such as:

- Overall quality
- Living area
- Number of bedrooms and bathrooms
- Basement area
- Garage capacity
- Year built
- Neighborhood
- Kitchen quality
- House style

This project uses historical housing data to train regression models and predict the sale price of a house.

The project compares three regression approaches:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression

After evaluation, **Lasso Regression** achieved the best overall performance and was selected as the final model.

---

## 🚀 Application

The trained model is integrated into a Flask web application.

Users provide important property information through a simple form, and the application returns the estimated sale price.

### Web Application

![House Price Prediction App](images/house_price_app.png)

---

## 🔄 Machine Learning Workflow

```text
Dataset
   ↓
Data Cleaning
   ↓
Missing Value Handling
   ↓
Feature Engineering
   ↓
One-Hot Encoding
   ↓
Train / Test Split
   ↓
Feature Scaling
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Model Selection
   ↓
Save Model + Scaler
   ↓
Flask Application
   ↓
House Price Prediction



## 🤖 Machine Learning Models
1. Linear Regression

Used as the baseline regression model.

2. Ridge Regression

Ridge Regression adds L2 regularization to reduce the impact of large coefficients and help control overfitting.

The project tested multiple values of alpha:

0.01
0.1
1
10
100

The best Ridge configuration was:

Alpha = 0.01
3. Lasso Regression

Lasso Regression uses L1 regularization, which can shrink some feature coefficients to zero.

This makes Lasso useful not only for regularization but also for feature selection.

The final Lasso model was selected for deployment.

📊 Model Evaluation

The models were evaluated using:

R² Score
Mean Absolute Error (MAE)
Mean Squared Error (MSE)
Root Mean Squared Error (RMSE)
Results
Model	R²	MAE	MSE	RMSE
Linear Regression	0.894909	16,252.46	8.425712e+08	29,027.08
Ridge Regression	0.895311	16,280.64	8.393504e+08	28,971.54
Lasso Regression	0.895639	16,225.02	8.367196e+08	28,926.11
Best Model

Lasso Regression

R²: 0.895639
MAE: 16,225.02
RMSE: 28,926.11

The model explains approximately 89.56% of the variance in the test-set house prices.

📈 Model Comparison

📉 Actual vs Predicted Prices

The following visualization compares the actual house prices with the prices predicted by the regression model.

📊 Residual Analysis

Residual analysis was performed to examine the prediction errors of the model.

🎯 Lasso Feature Selection

The final Lasso model was trained using 260 features after preprocessing and one-hot encoding.

Lasso reduced the coefficient of 4 features to zero:

Total Bsmt SF
Exterior 2nd_Other
Kitchen Qual_Po
Garage Qual_None

This demonstrates how L1 regularization can perform automatic feature selection.
