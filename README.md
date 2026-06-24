# Stock Market Prediction Tool


This project is a Python-based stock market analysis platform that allows users to analyse historical stock data, visualise trends, and compare the performance of multiple machine learning models through an interactive graphical interface.
The application was developed to explore the mathematics and implementation of machine learning algorithms while applying them to real-world financial data.


## Features
* Historical stock data analysis
* Interactive graphical user interface (GUI)
* Custom Linear Regression model
* Custom Logistic Regression model
* Custom Decision Tree Classifier
* Data visualisation and performance metrics
* Feature engineering using historical market data
* Model comparison on unseen test data


## Machine Learning Models

### Linear Regression

A Linear Regression model implemented from scratch using Gradient Descent optimisation.
The model predicts stock intraday returns using engineered features derived from historical market data.

### Logistic Regression

A Logistic Regression classifier implemented from scratch using a custom sigmoid function and Gradient Descent.
The model predicts the direction of future market movement and is evaluated using classification metrics.

### Decision Tree Classifier

A Decision Tree Classifier implemented from scratch using Gini Impurity to determine optimal splits.
The model is used for classification tasks and provides a comparison against Logistic Regression.


## Feature Engineering

Several additional features were created from the raw stock data, including:
* Moving averages
* Lagged returns
* Lagged trading volume
* Rolling return windows
* Previous market movement indicators
* Price range percentage

### Intraday Returns

The original regression model used previous closing prices as the prediction target, which produced unrealistically strong predictive performance due to the close relationship between consecutive prices.
To create a more meaningful forecasting problem, the model was redesigned to predict intraday returns instead:
Intraday Return = (Close Price − Open Price) / Open Price
This measures the percentage price change over a single trading day and provides a more challenging prediction task.


## Evaluation Metrics

The models are evaluated using appropriate performance measures:

### Regression

* Mean Squared Error (MSE)
* R² Score

### Classification

* Accuracy
* F1 Score


## Challenges

One of the most interesting challenges was designing features that provided useful information without introducing misleading relationships into the data.
Developing the algorithms from scratch also required careful implementation of optimisation methods, loss functions, tree construction, and model evaluation techniques.
Working with real financial data highlighted the difficulty of predictive modelling when data is noisy and constantly changing.


## Future Improvements

Potential future developments include:
* Random Forest implementation
* K-Nearest Neighbours
* Neural Networks
* Additional technical indicators
* Multi-stock portfolio analysis
* Improved visualisation tools
* Hyperparameter optimisation

## Technologies Used

* Python
* Tkinter
* Pandas
* NumPy
* Matplotlib
* yfinance
