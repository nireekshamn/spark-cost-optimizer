import pandas as pd
import joblib
import numpy as np

model = joblib.load("models/cost_model.pkl")

def recommend_config(data_size, skew_factor):
    best_cost = float("inf")
    best_config = None

    for executors in range(4, 40, 4):
        for memory in [4, 8, 16, 32]:
            for shuffle in [100, 200, 400, 800]:

                stage_time = (
                    data_size * 2
                    + skew_factor * 50
                    + (1000 / shuffle)
                )

                input_df = pd.DataFrame([{
                    "data_size_gb": data_size,
                    "executors": executors,
                    "executor_memory": memory,
                    "shuffle_partitions": shuffle,
                    "skew_factor": skew_factor,
                    "stage_time_sec": stage_time
                }])

                cost = model.predict(input_df)[0]

                if cost < best_cost:
                    best_cost = cost
                    best_config = (executors, memory, shuffle)

    return best_config, best_cost


if __name__ == "__main__":
    config, cost = recommend_config(200, 1.5)
    print("Best Config:", config)
    print("Estimated Cost:", cost)