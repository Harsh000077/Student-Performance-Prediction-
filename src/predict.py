import joblib
import numpy as np
import pandas as pd
import os

def predict(model, X_test, y_test):
    predictions = model.predict(X_test)

    # Save results
    results = pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions
    })

    os.makedirs("outputs", exist_ok=True)
    results.to_csv("outputs/results.csv", index=False)

    print("✅ Predictions saved in outputs/results.csv")

    return predictions


def predict_custom():
    model = joblib.load("models/model.pkl")

    print("\nEnter student details:")
    study_hours = float(input("Study hours: "))
    attendance = float(input("Attendance (%): "))
    previous_marks = float(input("Previous marks: "))
    sleep_hours = float(input("Sleep hours: "))

    student = np.array([[study_hours, attendance, previous_marks, sleep_hours]])
    prediction = model.predict(student)

    print("\n🎯 Predicted Score:", round(prediction[0], 2))