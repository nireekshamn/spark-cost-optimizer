# Spark Cost Optimizer 🚀

A Machine Learning project that predicts Spark job cost and recommends optimal cluster configurations.

## 🔥 Problem Statement

Spark jobs can become expensive due to poor configuration of:
- Executors
- Executor memory
- Shuffle partitions
- Data skew

This project builds a cost prediction model and recommends cheaper configurations.

## 🧠 Model Used

RandomForestRegressor (Scikit-Learn)

## 📊 Features

- data_size_gb
- executors
- executor_memory
- shuffle_partitions
- skew_factor
- stage_time_sec

## 🎯 Output

- Predicted job cost
- Recommended configuration for lowest cost

## ▶️ How to Run

Generate dataset:
python src/data_ingestion.py

Train model:
python src/model.py

Get recommendation:
python src/predict.py


## 🛠 Future Improvements

- XGBoost
- Bayesian Optimization
- Real Spark Event Log ingestion
- Streamlit UI