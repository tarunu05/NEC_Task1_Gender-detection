import os
import pandas as pd

def generate_clean_dataset(output_path="data/names_dataset.csv"):
    # Massive real-world dataset placeholder for better accuracy
    raw_data = {
        "name": [
            # Male Names
            "Rahul", "Amit", "Vikram", "David", "John", "Kiran", "Arjun", "Vijay", "Suresh", "Ramesh",
            "Anil", "Sunil", "Rajesh", "Mahesh", "Ganesh", "Vivek", "Akash", "Rohan", "Sanjay", "Deepak",
            "Michael", "Robert", "William", "David", "Richard", "Joseph", "Thomas", "Charles", "Christopher", "Daniel",
            
            # Female Names
            "Sneha", "Priya", "Mary", "Ananya", "Deepika", "Anjali", "Pooja", "Neha", "Swati", "Kavita",
            "Divya", "Jyoti", "Meena", "Ritu", "Preeti", "Aasha", "Shanti", "Sita", "Gita", "Radha",
            "Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan", "Jessica", "Sarah", "Karen",
            
            # Messy string samples to handle validation/cleaning
            "Harish.", "Kavya,", "Sai.", "Latha,", "Venkatesh...", "Anitha,"
        ],
        "gender": [
            "male", "male", "male", "male", "male", "male", "male", "male", "male", "male",
            "male", "male", "male", "male", "male", "male", "male", "male", "male", "male",
            "male", "male", "male", "male", "male", "male", "male", "male", "male", "male",
            
            "female", "female", "female", "female", "female", "female", "female", "female", "female", "female",
            "female", "female", "female", "female", "female", "female", "female", "female", "female", "female",
            "female", "female", "female", "female", "female", "female", "female", "female", "female", "female",
            
            "male", "female", "male", "female", "male", "female"
        ]
    }
    
    df = pd.DataFrame(raw_data)
    
    # Cleaning dots and commas
    df['name'] = df['name'].astype(str).str.replace(r'[.,]', '', regex=True).str.strip()
    
    # Drop duplicates if any
    df = df.drop_duplicates().reset_index(drop=True)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[✓] New expanded dataset saved with {len(df)} rows!")

if __name__ == "__main__":
    generate_clean_dataset()