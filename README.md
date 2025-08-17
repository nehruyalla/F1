# F1 Race Outcome Predictor 

## Project Summary

This project uses Python and machine learning to predict the finishing position of drivers in a Formula 1 race. The model is trained on data from the 2024 F1 season, using the `fastf1` library to access race data and `scikit-learn` for model training and evaluation.

The final model is a **Random Forest Regressor** that uses engineered features to predict race outcomes.

***

## Key Features

* **Data Source:** Fetches official F1 race and qualifying data using the `fastf1` library.
* **Feature Engineering:**
    * Uses **Grid Position**, **Team Name** (one-hot encoded), and an engineered **"Driver Skill"** score as predictive features.
    * The "Driver Skill" score is calculated as the driver's average positions gained or lost (`GridPosition` - `Position`) from the training data.
* **Modeling:** 
    * Compares a simple Linear Regression model with a more powerful Random Forest Regressor.
    * The final Random Forest model achieves a **Mean Absolute Error (MAE) of 3.42** on the full-season test data.

***

## How to Run the Project

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd <your-repo-folder>
    ```
2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate
    ```
3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
4.  **Run the prediction script:**
    ```bash
    python predict_next_race.py
    ```

***

## Results and Findings

The final model's MAE of **3.42** indicates that, on average, its prediction for a driver's finishing position is off by about 3.4 places.

The most important features in determining the outcome were found to be the engineered **Driver Skill** score and the starting **Grid Position**, confirming that both inherent driver ability and qualifying performance are the strongest predictors in this model.
