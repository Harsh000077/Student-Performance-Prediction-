import pandas as pd
import numpy as np
import os

def generate_and_preprocess():
    np.random.seed(42)
    n = 200

    data = pd.DataFrame({
        "study_hours": np.random.randint(1, 10, n),
        "attendance": np.random.randint(50, 100, n),
        "previous_marks": np.random.randint(40, 100, n),
        "sleep_hours": np.random.randint(4, 9, n)
    })

    # Target variable
    data["final_score"] = (
        data["study_hours"] * 5 +
        data["attendance"] * 0.3 +
        data["previous_marks"] * 0.4 +
        data["sleep_hours"] * 2 +
        np.random.randint(-10, 10, n)
    )

    os.makedirs("data", exist_ok=True)
    data.to_csv("data/student_data.csv", index=False)

    print("✅ Data created in data/student_data.csv")

    return data