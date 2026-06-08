from src.data_generator import generate_clean_dataset
from src.train import train_pipeline
from src.predict import GenderPredictor

def main():
    print("=== Execution Phase 1: Data Generation & Prep ===")
    generate_clean_dataset()
    
    print("\n=== Execution Phase 2: Feature Engineering & Training ===")
    train_pipeline()
    
    print("=== Execution Phase 3: Real-Time Inference Mock ===")
    predictor = GenderPredictor()
    
    # Interactive query simulation
    sample_name = "Sneha"
    gender, conf = predictor.predict(sample_name)
    print(f"Result -> The name '{sample_name}' is predicted as {gender.upper()} with {conf:.1f}% confidence.")

if __name__ == "__main__":
    main()