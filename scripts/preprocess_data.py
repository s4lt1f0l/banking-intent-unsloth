import os
import urllib.request
import pandas as pd

def download_datasets():
    # Define the download URLs
    train_url = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"
    test_url = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
    
    # Define the target directory where the datasets will be saved
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    os.makedirs(data_dir, exist_ok=True)
    
    # Download train.csv
    train_path = os.path.join(data_dir, "train.csv")
    if not os.path.exists(train_path):
        print(f"Downloading train data to {train_path}...")
        urllib.request.urlretrieve(train_url, train_path)
        print("train.csv downloaded successfully!")
    
    # Download test.csv
    test_path = os.path.join(data_dir, "test.csv")
    if not os.path.exists(test_path):
        print(f"Downloading test data to {test_path}...")
        urllib.request.urlretrieve(test_url, test_path)
        print("test.csv downloaded successfully!")

def strip_quotes_from_csv_text():
    """Strip leading/trailing double quotes from the 'text' column in train.csv and test.csv."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")

    filename = 'train.csv'
    file_path = os.path.join(data_dir, filename)
    if os.path.exists(file_path):
        print(f"Stripping quotes from {file_path}...")
        df = pd.read_csv(file_path)
        df['text'] = df['text'].str.strip('"')
        df.to_csv(file_path, index=False)
        print(f"Done: removed double quotes from 'text' column in {filename}!")
    else:
        print(f"Warning: Could not find {file_path}, skipping.")

if __name__ == "__main__":
    download_datasets()
    #strip_quotes_from_csv_text()
