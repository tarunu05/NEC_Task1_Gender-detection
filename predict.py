import joblib
from src.features import extract_name_features

class GenderPredictor:
    def __init__(self, model_path="data/gender_model.pkl"):
        self.pipeline = joblib.load(model_path)
        
    def predict(self, name):
        # Format input name and extract features
        features = extract_name_features(name)
        prediction = self.pipeline.predict([features])[0]
        # Get probability scores
        probabilities = self.pipeline.predict_proba([features])[0]
        max_prob = max(probabilities) * 100
        
        return prediction, max_prob

if __name__ == "__main__":
    predictor = GenderPredictor()
    test_names = ["Sneha", "Rahul", "Jessica", "Alex"]
    
    print("--- Running Test Predictions ---")
    for name in test_names:
        gender, confidence = predictor.predict(name)
        print(f"Name: {name:10} -> Predicted Gender: {gender:6} ({confidence:.2f}% Confidence)")