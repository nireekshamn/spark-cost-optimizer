import pandas as pd
import numpy as np

def generate_spark_data(n_samples=2000):
    np.random.seed(42)

    data_size = np.random.uniform(5, 500, n_samples)  # GB
    executors = np.random.randint(2, 50, n_samples)
    executor_memory = np.random.choice([4, 8, 16, 32], n_samples)
    shuffle_partitions = np.random.randint(50, 1000, n_samples)
    skew_factor = np.random.uniform(0.5, 3.0, n_samples)

    stage_time = (
        data_size * 2
        + skew_factor * 50
        + (1000 / shuffle_partitions)
        + np.random.normal(0, 20, n_samples)
    )

    cost = (
        executors * executor_memory * 0.05
        + stage_time * 0.02
    )

    df = pd.DataFrame({
        "data_size_gb": data_size,
        "executors": executors,
        "executor_memory": executor_memory,
        "shuffle_partitions": shuffle_partitions,
        "skew_factor": skew_factor,
        "stage_time_sec": stage_time,
        "cost": cost
    })

    return df


if __name__ == "__main__":
    df = generate_spark_data()
    df.to_csv("data/raw/spark_metrics.csv", index=False)
    print("Dataset generated!")