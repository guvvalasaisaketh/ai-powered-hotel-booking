# AI-Powered Hotel Booking Cancellation Prediction, Customer Segmentation and Room Price Estimation Using Explainable Machine Learning

## Project Overview

This project uses machine learning to predict hotel booking cancellations, estimate room prices and identify customer segments. It includes three machine learning areas: classification, regression and clustering, along with Explainable AI using SHAP. The models are developed in Python and integrated into an interactive Streamlit application.

## Dataset

The hotel_bookings.csv dataset contains historical hotel booking information, including customer details, booking behaviour, cancellation status, room types and average daily rates (ADR).

## Jupyter Notebook (Hotel_booking.ipynb)

The Jupyter Notebook contains the complete machine learning workflow, including data inspection, data cleaning, exploratory data analysis, feature engineering, feature selection, preprocessing, model training, hyperparameter tuning and performance evaluation.

**Classification:** Logistic Regression, Random Forest and Gradient Boosting are implemented to predict hotel booking cancellations. Model performance is evaluated using accuracy, precision, recall, F1-score and ROC-AUC. The tuned Random Forest Classifier is selected for the application.

**Regression:** Linear Regression, Random Forest and XGBoost are implemented to estimate the average daily rate. Ridge Regression is also used as a regularised alternative to Linear Regression. Models are evaluated using MAE, MSE, RMSE and R². The tuned XGBoost Regressor is selected for the application.

**Clustering:** K-Means, Agglomerative Clustering and DBSCAN are implemented to identify customer segments. Models are evaluated using the Silhouette Score, Davies-Bouldin Index and Calinski-Harabasz Score. K-Means with three clusters is selected as the final model.

**Explainable AI:** SHAP is applied to the selected classification and regression models to identify important features and explain their influence on predictions.

The final trained model pipelines are exported using Joblib for integration into the Streamlit application.

## Streamlit Application (app.py)

The app.py file contains the interactive web application. It loads the three saved machine learning pipelines and allows users to enter customer and booking information through input fields. Feature calculations and preprocessing are handled automatically before generating predictions.

The application provides three features: booking cancellation prediction with cancellation probability, room price estimation based on booking details and customer segmentation with the predicted customer group.

Input validation is included to prevent invalid predictions.

## Installation

Download the repository and open the project folder in a terminal. Make sure Python is installed, then install the required libraries using:

```bash
pip install streamlit pandas numpy scikit-learn==1.6.1 xgboost joblib matplotlib seaborn shap
```

## How to Run the Jupyter Notebook

Open Hotel_booking.ipynb in Jupyter Notebook and ensure that hotel_bookings.csv is available in the working directory. Run all cells sequentially to perform the analysis, train and evaluate the models, generate SHAP plots and export the trained model.

## How to Run the Application

Ensure that app.py, the image assets and the following trained model files are available in the same project folder: classification_model.pkl, regression_model.pkl and clustering_model.pkl.

Open the terminal in the project folder and execute:

```bash
streamlit run app.py
```

The application will open in the browser at:

http://localhost:8501

Select the required feature from the sidebar, enter the relevant details and click the prediction button to view the results.
