# **Car Price Prediction** 

This project uses machine learning regression models to predict the selling price of a used car based on details such as kilometres driven, car age, fuel type, seller type, transmission, previous-owner category and brand. 

The project is implemented in the model.ipynb Jupyter Notebook. It covers data preparation, exploratory data analysis, preprocessing, model training, evaluation and prediction for a new car. 

## **Dataset** 

The notebook reads a CSV file named car_data.csv. 

The dataset is expected to contain the following columns: 

|**Column**|**Description**|
|---|---|
|name|Name or model of the car. The first word is<br>extracted as the brand.|
|year|Manufacturing year of the car.|
|selling_price|Selling price of the car and the target<br>variable.|
|km_driven|Distance driven by the car in kilometres.|
|fuel|Fuel type.|
|seller_type|Type of seller.|
|transmission|Transmission type.|
|owner|Previous-owner category.|



The notebook creates two additional features: 

- car_age: calculated by subtracting the manufacturing year from 2026. brand: extracted from the first word of the name column. 

The original name and year columns are removed after these features are created. 

## **Project Workflow** 

1. Load the dataset using Pandas. 

2. Display the first rows, dataset information and missing-value counts. 

3. Remove duplicate rows and rows with a selling price that is not greater than zero. 

4. Create the car_age and brand features. 

5. Perform exploratory data analysis using plots. 

6. Split the data into training and testing sets using an 80:20 ratio. 

7. Detect outliers in km_driven using the IQR method and cap values using limits calculated from the training data. 

8. Apply log1p() to the training target variable. 

9. Preprocess the data using a ColumnTransformer: Numerical features are passed through without modification. Categorical features are converted using OneHotEncoder. 

10. Train and evaluate three regression models. 

11. Plot actual versus predicted selling prices using the Random Forest model. 

12. Use the trained Random Forest model to predict the selling price of a new car. 

## **Exploratory Data Analysis** 

The notebook generates the following visualizations: 

- Selling price distribution. 

- Car age versus selling price. Kilometres driven versus selling price. Fuel type versus selling price. 

## **Machine Learning Models** 

The notebook trains these three regression models separately: 

|**Model**|**Description**|
|---|---|
|Linear Regression|Learns a linear relationship between the<br>input features and selling price.|
|Decision Tree Regressor|Predicts prices using decision-based splits in<br>the input features.|
|Random Forest Regressor|Combines predictions from multiple<br>decision trees.|



Each model is trained using a Scikit-learn Pipeline that combines preprocessing and the regression model. 

## **Model Evaluation** 

The models are evaluated using three regression metrics: 

- **MAE (Mean Absolute Error):** The average absolute difference between actual and predicted selling prices. Lower values indicate better predictions. 

- **RMSE (Root Mean Squared Error):** The square root of the average squared prediction error. It gives greater weight to larger errors. Lower values are better. 

- **R² Score:** Measures how much variation in the target values is explained by the model. A value closer to 1 generally indicates a better fit. 

Predictions are converted back to the original selling-price scale using expm1() before the metrics are calculated. 

|**Model**|**MAE**|**RMSE**|**R² score**|
|---|---|---|---|
|Linear Regression|165333.81|398689.57|0.5066|
|Decision Tree|179509.58|448320.76|0.3761|
|Random Forest|148406.83|349565.63|0.6207|



## **Prediction for a New Car** 

The notebook includes a predict_car_price() function. It accepts these inputs: 

- Kilometres driven. 

- Fuel type. 

- Seller type. 

- Transmission. 

- Previous-owner category. 

- Car age. Brand. 

The function uses the trained Random Forest pipeline to predict and return the estimated selling price. 

An example prediction is included in the final cells of the notebook. You can change its input values to test other car details. 

## **Project Structure** 

Keep the notebook and dataset in the following structure: 

Car-Sales-Prediction-Model/ 

├── data/ │ └── car_data.csv ├── model.ipynb └── README.md 

The notebook currently loads the dataset using an absolute file path. If your project is stored in a different location, update the pd.read_csv() path in the data-loading cell. For a project folder with the structure shown above, you can use: 

df = pd.read_csv("data/car_data.csv") 

## **Requirements** 

Install the required Python libraries: 

pip install numpy pandas matplotlib seaborn scikit-learn 

## **How to Run** 

1. Download or clone the project. 

2. Place car_data.csv inside the data folder. 

3. Open model.ipynb using Jupyter Notebook, JupyterLab or VS Code. 

4. Check that the CSV file path in the data-loading cell is correct. 

5. Run the notebook cells from top to bottom. 

6. Review the MAE, RMSE and R² scores printed after each model. 

7. Use the prediction function to estimate the price of a new car. 

## **Notes** 

The train-test split uses random_state=42 so the split is repeatable for the same dataset. 

- The reference year for calculating car age is set to 2026. 

- The IQR limits for km_driven are calculated from the training set and applied to both training and testing data. 

- The target variable is log-transformed during model training, and predictions are converted back to the original scale for evaluation. 

The Random Forest model is used for the actual-versus-predicted plot and the example new-car prediction. 

- The notebook does not include cross-validation, automatic model comparison, automatic best-model selection, feature-importance analysis or model saving. 

- Model performance depends on the dataset and the selected model settings. 

