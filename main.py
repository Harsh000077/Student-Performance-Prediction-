from src.preprocess import generate_and_preprocess
from src.train import train_model
from src.predict import predict, predict_custom

def main():
    print("🚀 Student Performance Prediction System\n")

    # Step 1: Data
    generate_and_preprocess()

    # Step 2: Train
    model, X_test, y_test = train_model()

    # Step 3: Predict on test data
    predict(model, X_test, y_test)

    # Step 4: Custom prediction
    predict_custom()


if __name__ == "__main__":
    main()