"""
NSL-KDD Data Loader with Mock Data Support

This module provides utilities to:
1. Download NSL-KDD dataset from official sources
2. Generate mock data for local testing
3. Load and validate dataset files
"""

import pandas as pd
import numpy as np
import os
import urllib.request
from typing import Tuple

class NSL_KDD_Loader:
    """
    Handles NSL-KDD dataset loading with automatic download and mock data generation.
    """
    
    # Official NSL-KDD URLs
    URLS = {
        'train': 'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt',
        'test': 'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt'
    }
    
    # NSL-KDD column names
    COL_NAMES = [
        "duration", "protocol_type", "service", "flag", "src_bytes",
        "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
        "num_failed_logins", "logged_in", "num_compromised", "root_shell",
        "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login",
        "is_guest_login", "count", "srv_count", "serror_rate",
        "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
        "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate",
        "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate", "label", "difficulty"
    ]
    
    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Directory to store/load data files
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def download_dataset(self, force: bool = False) -> Tuple[str, str]:
        """
        Download NSL-KDD dataset from official repository.
        
        Args:
            force: If True, re-download even if files exist
            
        Returns:
            Tuple of (train_path, test_path)
        """
        train_path = os.path.join(self.data_dir, "KDDTrain+.txt")
        test_path = os.path.join(self.data_dir, "KDDTest+.txt")
        
        if not force and os.path.exists(train_path) and os.path.exists(test_path):
            print("Dataset files already exist. Use force=True to re-download.")
            return train_path, test_path
        
        print("Downloading NSL-KDD dataset...")
        
        # Download train set
        if force or not os.path.exists(train_path):
            print(f"  Downloading training set from {self.URLS['train']}")
            urllib.request.urlretrieve(self.URLS['train'], train_path)
            print(f"  Saved to {train_path}")
        
        # Download test set
        if force or not os.path.exists(test_path):
            print(f"  Downloading test set from {self.URLS['test']}")
            urllib.request.urlretrieve(self.URLS['test'], test_path)
            print(f"  Saved to {test_path}")
        
        print("Download completed!")
        return train_path, test_path
    
    def generate_mock_data(self, n_train: int = 1000, n_test: int = 500) -> Tuple[str, str]:
        """
        Generate mock NSL-KDD data for local testing.
        
        Args:
            n_train: Number of training samples
            n_test: Number of test samples
            
        Returns:
            Tuple of (train_path, test_path)
        """
        print(f"Generating mock data: {n_train} train samples, {n_test} test samples...")
        
        np.random.seed(42)
        
        # Generate mock train data
        train_data = self._generate_mock_samples(n_train)
        train_path = os.path.join(self.data_dir, "KDDTrain+_mock.txt")
        train_data.to_csv(train_path, header=False, index=False)
        print(f"  Mock training set saved to {train_path}")
        
        # Generate mock test data
        test_data = self._generate_mock_samples(n_test)
        test_path = os.path.join(self.data_dir, "KDDTest+_mock.txt")
        test_data.to_csv(test_path, header=False, index=False)
        print(f"  Mock test set saved to {test_path}")
        
        return train_path, test_path
    
    def _generate_mock_samples(self, n_samples: int) -> pd.DataFrame:
        """
        Generate synthetic samples with realistic NSL-KDD characteristics.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            DataFrame with mock data
        """
        data = {}
        
        # Numerical features - using realistic ranges
        data['duration'] = np.random.exponential(scale=50, size=n_samples).astype(int)
        data['src_bytes'] = np.random.exponential(scale=1000, size=n_samples).astype(int)
        data['dst_bytes'] = np.random.exponential(scale=500, size=n_samples).astype(int)
        
        # Binary features
        binary_cols = ['land', 'logged_in', 'root_shell', 'su_attempted', 
                      'is_host_login', 'is_guest_login']
        for col in binary_cols:
            data[col] = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
        
        # Count features
        count_cols = ['wrong_fragment', 'urgent', 'hot', 'num_failed_logins',
                     'num_compromised', 'num_root', 'num_file_creations',
                     'num_shells', 'num_access_files', 'num_outbound_cmds']
        for col in count_cols:
            data[col] = np.random.poisson(lam=0.5, size=n_samples)
        
        # Traffic statistics
        data['count'] = np.random.randint(1, 500, size=n_samples)
        data['srv_count'] = np.random.randint(1, 500, size=n_samples)
        
        # Rate features (0 to 1)
        rate_cols = ['serror_rate', 'srv_serror_rate', 'rerror_rate', 
                    'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
                    'srv_diff_host_rate', 'dst_host_same_srv_rate',
                    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
                    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
                    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
                    'dst_host_srv_rerror_rate']
        for col in rate_cols:
            data[col] = np.random.beta(a=2, b=5, size=n_samples)
        
        # Host counts
        data['dst_host_count'] = np.random.randint(1, 255, size=n_samples)
        data['dst_host_srv_count'] = np.random.randint(1, 255, size=n_samples)
        
        # Categorical features
        data['protocol_type'] = np.random.choice(['tcp', 'udp', 'icmp'], 
                                                 size=n_samples, p=[0.7, 0.2, 0.1])
        
        services = ['http', 'smtp', 'ftp', 'ftp_data', 'ssh', 'telnet', 'dns', 
                   'pop3', 'imap4', 'private', 'other']
        data['service'] = np.random.choice(services, size=n_samples)
        
        flags = ['SF', 'S0', 'REJ', 'RSTR', 'RSTO', 'SH', 'S1', 'S2', 'RSTOS0', 'S3', 'OTH']
        data['flag'] = np.random.choice(flags, size=n_samples)
        
        # Labels - 70% normal, 30% attacks
        attack_types = ['normal', 'neptune', 'warezclient', 'ipsweep', 'portsweep',
                       'teardrop', 'nmap', 'satan', 'smurf', 'pod', 'back',
                       'guess_passwd', 'ftp_write', 'multihop', 'rootkit',
                       'buffer_overflow', 'imap', 'warezmaster', 'phf', 'land',
                       'loadmodule', 'spy', 'perl']
        data['label'] = np.random.choice(attack_types, size=n_samples, 
                                        p=[0.7] + [0.3/22]*22)
        
        # Difficulty level (0-21)
        data['difficulty'] = np.random.randint(0, 22, size=n_samples)
        
        # Create DataFrame with correct column order
        df = pd.DataFrame(data)
        df = df[self.COL_NAMES]
        
        return df
    
    def load_data(self, train_path: str = None, test_path: str = None, 
                  use_mock: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load NSL-KDD data from files.
        
        Args:
            train_path: Path to training data file (optional)
            test_path: Path to test data file (optional)
            use_mock: If True, use mock data files
            
        Returns:
            Tuple of (train_df, test_df)
        """
        if use_mock:
            # Check if mock files exist, generate if not
            mock_train = os.path.join(self.data_dir, "KDDTrain+_mock.txt")
            mock_test = os.path.join(self.data_dir, "KDDTest+_mock.txt")
            
            if not os.path.exists(mock_train) or not os.path.exists(mock_test):
                train_path, test_path = self.generate_mock_data()
            else:
                train_path, test_path = mock_train, mock_test
        else:
            # Use provided paths or default paths
            if train_path is None:
                train_path = os.path.join(self.data_dir, "KDDTrain+.txt")
            if test_path is None:
                test_path = os.path.join(self.data_dir, "KDDTest+.txt")
            
            # Check if files exist
            if not os.path.exists(train_path) or not os.path.exists(test_path):
                raise FileNotFoundError(
                    f"Data files not found. Please run download_dataset() first "
                    f"or use use_mock=True for testing."
                )
        
        print(f"Loading data from:\n  Train: {train_path}\n  Test: {test_path}")
        
        # Load CSV files without headers
        df_train = pd.read_csv(train_path, header=None, names=self.COL_NAMES)
        df_test = pd.read_csv(test_path, header=None, names=self.COL_NAMES)
        
        print(f"Loaded successfully:")
        print(f"  Train: {df_train.shape[0]} samples, {df_train.shape[1]} features")
        print(f"  Test: {df_test.shape[0]} samples, {df_test.shape[1]} features")
        print(f"  Label distribution (train): {df_train['label'].value_counts().to_dict()}")
        
        return df_train, df_test
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate that DataFrame has correct NSL-KDD structure.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if valid, raises ValueError otherwise
        """
        # Check columns
        if list(df.columns) != self.COL_NAMES:
            raise ValueError(f"Invalid columns. Expected {len(self.COL_NAMES)} columns.")
        
        # Check for missing values
        if df.isnull().any().any():
            raise ValueError("Dataset contains missing values.")
        
        # Check categorical columns
        if not df['protocol_type'].dtype == 'object':
            raise ValueError("protocol_type should be categorical.")
        
        print("Data validation passed!")
        return True


if __name__ == "__main__":
    # Example usage
    print("NSL-KDD Data Loader Module")
    print("=" * 50)
    
    loader = NSL_KDD_Loader()
    
    # For local testing with mock data
    print("\n1. Generating mock data for local testing...")
    train_path, test_path = loader.generate_mock_data(n_train=1000, n_test=500)
    
    print("\n2. Loading mock data...")
    df_train, df_test = loader.load_data(use_mock=True)
    
    print("\n3. Validating data structure...")
    loader.validate_data(df_train)
    loader.validate_data(df_test)
    
    print("\nData loader ready! Use use_mock=True for local testing.")
