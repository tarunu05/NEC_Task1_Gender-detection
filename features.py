import pandas as pd

def extract_name_features(name):
    """Extracts advanced character-level features from a name string."""
    name = str(name).lower().strip()
    if not name:
        return {}
        
    return {
        'last_char': name[-1],
        'last_two_chars': name[-2:] if len(name) > 1 else name[-1],
        'last_three_chars': name[-3:] if len(name) > 2 else name[-1],
        'first_char': name[0],
        'name_length': len(name),
        'vowels_count': sum(1 for char in name if char in 'aeiou'),
        'ends_with_vowel': 1 if name[-1] in 'aeiou' else 0
    }

def transform_dataset(df):
    """Applies feature extraction across a full dataframe."""
    features_list = [extract_name_features(name) for name in df['name']]
    features_df = pd.DataFrame(features_list)
    return features_df