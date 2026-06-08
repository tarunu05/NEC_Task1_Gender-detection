import joblib
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from src.features import transform_dataset

def train_pipeline(data_path="data/names_dataset.csv", model_path="data/gender_model.pkl"):
    df = pd.read_csv(data_path)
    
    # Feature Extraction
    X = transform_dataset(df)
    y = df['gender']
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Advanced Pipeline: Converts dictionary features to vectors, then trains Random Forest
    pipeline = Pipeline([
        ('vectorizer', DictVectorizer(sparse=False)),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    print("Training the Gender Classification Model...")
    pipeline.fit(X_train.to_dict(orient='records'), y_train)
    
    # Evaluate
    predictions = pipeline.predict(X_test.to_dict(orient='records'))
    print("\n--- Model Evaluation Report ---")
    print(classification_report(y_test, predictions))
    
    # Save the pipeline asset
    joblib.dump(pipeline, model_path)
    print(f"[✓] Trained pipeline saved to {model_path}\n")

if __name__ == "__main__":
    train_pipeline()