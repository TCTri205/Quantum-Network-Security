import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.decomposition import PCA
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

class NSL_KDD_Preprocessor:
    """
    Optimized Preprocessor for NSL-KDD Quantum SVM Pipeline.
    
    Pipeline Steps:
    1. Feature Engineering: Create domain-specific features.
    2. Encoding: 
       - Low-cardinality (Protocol, Flag): OneHotEncoder
       - High-cardinality (Service): TargetEncoder (prevents dimensionality explosion)
    3. Scaling: MinMaxScaler to [0, pi] for quantum rotation gates.
    4. Dimensionality Reduction (2-Stage):
       - Stage 1: SelectKBest (Mutual Info) -> 20 features
       - Stage 2: PCA -> 4 features (for 4 Qubits)
    """
    
    def __init__(self, target_components=4, selection_k=20, use_pca=True):
        """
        Args:
            target_components: Number of final dimensions (default 4 for 4 qubits)
            selection_k: Number of features to select in Stage 1 (default 20)
            use_pca: If True, use PCA for Stage 2 reduction. If False, return
                     selected features for external reduction (e.g., Autoencoder)
        """
        self.target_components = target_components
        self.selection_k = selection_k
        self.use_pca = use_pca
        self.col_names = [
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
        
        # State objects
        self.feature_selector = None
        self.pca = None
        self.scaler = None
        self.target_encoder = None
        self.one_hot_encoder = None
        self.label_encoder = None
        self.selected_features_names = None
        
    def load_data(self, train_path, test_path):
        """Loads data and adds headers."""
        print("Loading data...")
        # NSL-KDD raw files usually don't have headers
        df_train = pd.read_csv(train_path, header=None, names=self.col_names)
        df_test = pd.read_csv(test_path, header=None, names=self.col_names)
        
        # Separate difficulty (metadata) and drop it from X
        self.train_difficulty = df_train['difficulty']
        self.test_difficulty = df_test['difficulty']
        
        df_train = df_train.drop('difficulty', axis=1)
        df_test = df_test.drop('difficulty', axis=1)
        
        print(f"Train shape: {df_train.shape}, Test shape: {df_test.shape}")
        return df_train, df_test

    def feature_engineering(self, df):
        """Applies domain-specific feature engineering."""
        # Avoid division by zero
        df['packet_rate'] = df['count'] / (df['duration'] + 1e-6)
        df['error_rate'] = df['serror_rate'] + df['rerror_rate']
        df['compromised_condition'] = (
            df['num_compromised'] + df['num_root'] + df['num_file_creations']
        )
        df['same_srv_rate_diff'] = df['same_srv_rate'] - df['diff_srv_rate']
        df['src_dst_bytes_product'] = df['src_bytes'] * df['dst_bytes']
        
        return df

    def _separate_features(self, df):
        """Separates features (X) and target (y)."""
        y = df['label']
        X = df.drop('label', axis=1)
        return X, y

    def process(self, df_train, df_test, return_intermediate=False):
        """
        Executes the full pipeline:
        Eng -> Encode -> Scale -> Select -> PCA/Autoencoder
        
        Args:
            df_train: Training DataFrame
            df_test: Test DataFrame
            return_intermediate: If True, returns data after SelectKBest (before final reduction)
                                 This is used when external reduction (Autoencoder) is needed.
        
        Returns:
            If return_intermediate=False:
                (X_train_final, X_test_final, y_train, y_test)
            If return_intermediate=True:
                (X_train_selected, X_test_selected, y_train, y_test)
        """
        print("--- Starting Pipeline Processing ---")
        
        # 0. Handle Difficulty (Metadata)
        if 'difficulty' in df_train.columns:
            self.train_difficulty = df_train['difficulty']
            df_train = df_train.drop('difficulty', axis=1)
        else:
            self.train_difficulty = None
            
        if 'difficulty' in df_test.columns:
            self.test_difficulty = df_test['difficulty']
            df_test = df_test.drop('difficulty', axis=1)
        else:
            self.test_difficulty = None
        
        # 1. Feature Engineering
        print("1. Feature Engineering...")
        df_train = self.feature_engineering(df_train)
        df_test = self.feature_engineering(df_test)
        
        X_train, y_train = self._separate_features(df_train)
        X_test, y_test = self._separate_features(df_test)
        
        # 2. Encoding Targets (Labels)
        # Binary Classification for now: Normal vs Attack
        print("2. Encoding Labels (Binary: Normal=0, Attack=1)...")
        self.label_encoder = LabelEncoder()
        # Convert all attack types to 'attack', 'normal' stays 'normal'
        y_train_binary = y_train.apply(lambda x: 0 if x == 'normal' else 1).values
        y_test_binary = y_test.apply(lambda x: 0 if x == 'normal' else 1).values
        
        # 3. Handling Categorical Features
        print("3. Encoding Categorical Features...")
        cat_cols_low = ['protocol_type', 'flag']
        cat_cols_high = ['service'] # High cardinality -> Target Encoding
        num_cols = [c for c in X_train.columns if c not in cat_cols_low + cat_cols_high]
        
        # A. Target Encoding for Service (Fit on Train ONLY)
        self.target_encoder = TargetEncoder(cols=cat_cols_high, smoothing=10)
        X_train_encoded = self.target_encoder.fit_transform(X_train, y_train_binary)
        X_test_encoded = self.target_encoder.transform(X_test)
        
        # B. OneHot for Low Cardinality
        self.one_hot_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        # We need to manually manage columns to recombine later
        # However, a simpler approach is to process specific columns and concat
        
        # Let's process the dataframe parts:
        # Part 1: Numerical + TargetEncoded Columns
        # Note: TargetEncoder returns the whole DF with encoded cols replacing originals
        # So X_train_encoded already has numericals + encoded service. 
        # We just need to OneHot the low-cardinality ones.
        
        X_train_oh = self.one_hot_encoder.fit_transform(X_train_encoded[cat_cols_low])
        X_test_oh = self.one_hot_encoder.transform(X_test_encoded[cat_cols_low])
        
        # Get feature names for OneHot
        oh_feature_names = self.one_hot_encoder.get_feature_names_out(cat_cols_low)
        
        # Combine: Dropping original low-card cols and adding OneHot cols
        X_train_final = X_train_encoded.drop(cat_cols_low, axis=1)
        X_test_final = X_test_encoded.drop(cat_cols_low, axis=1)
        
        # Concat numpy arrays is faster/easier here, but let's keep DF for SelectKBest column names
        X_train_final = pd.concat([
            X_train_final.reset_index(drop=True), 
            pd.DataFrame(X_train_oh, columns=oh_feature_names)
        ], axis=1)
        
        X_test_final = pd.concat([
            X_test_final.reset_index(drop=True), 
            pd.DataFrame(X_test_oh, columns=oh_feature_names)
        ], axis=1)
        
        print(f"   Shape after Encoding: {X_train_final.shape}")
        
        # 4. Scaling (0 to PI)
        print("4. Scaling features to [0, pi]...")
        self.scaler = MinMaxScaler(feature_range=(0, np.pi))
        X_train_scaled = self.scaler.fit_transform(X_train_final)
        X_test_scaled = self.scaler.transform(X_test_final)
        
        # Convert back to DF to keep column names for Selector
        X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train_final.columns)
        X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test_final.columns)

        # 5. Dimensionality Reduction - Stage 1: SelectKBest
        print(f"5. Stage 1 Reduction: SelectKBest (k={self.selection_k})...")
        self.feature_selector = SelectKBest(mutual_info_classif, k=self.selection_k)
        X_train_selected = self.feature_selector.fit_transform(X_train_scaled_df, y_train_binary)
        X_test_selected = self.feature_selector.transform(X_test_scaled_df)
        
        # Log selected features
        selected_mask = self.feature_selector.get_support()
        self.selected_features_names = X_train_scaled_df.columns[selected_mask].tolist()
        print(f"   Selected features: {self.selected_features_names}")
        
        # Return intermediate data if requested (for Autoencoder)
        if return_intermediate:
            print("6. Returning intermediate data (before Stage 2 reduction)...")
            print(f"   Shape: {X_train_selected.shape}")
            return X_train_selected, X_test_selected, y_train_binary, y_test_binary
        
        # 6. Dimensionality Reduction - Stage 2: PCA or None
        if self.use_pca:
            print(f"6. Stage 2 Reduction: PCA (n={self.target_components})...")
            self.pca = PCA(n_components=self.target_components)
            X_train_final = self.pca.fit_transform(X_train_selected)
            X_test_final = self.pca.transform(X_test_selected)
            
            print(f"   Explained Variance Ratio: {self.pca.explained_variance_ratio_}")
            print(f"   Total Variance Explained: {np.sum(self.pca.explained_variance_ratio_):.2%}")
        else:
            print("6. Skipping PCA (use_pca=False). Returning selected features...")
            X_train_final = X_train_selected
            X_test_final = X_test_selected
        
        return X_train_final, X_test_final, y_train_binary, y_test_binary

    def save_processed_data(self, X_train, X_test, y_train, y_test, output_dir="data/processed"):
        """Saves processed arrays to .npy files."""
        os.makedirs(output_dir, exist_ok=True)
        np.save(os.path.join(output_dir, "X_train_pca.npy"), X_train)
        np.save(os.path.join(output_dir, "X_test_pca.npy"), X_test)
        np.save(os.path.join(output_dir, "y_train.npy"), y_train)
        np.save(os.path.join(output_dir, "y_test.npy"), y_test)
        
        # Also save the metadata/difficulty if needed later
        if hasattr(self, 'train_difficulty') and self.train_difficulty is not None:
            np.save(os.path.join(output_dir, "train_difficulty.npy"), self.train_difficulty)
        if hasattr(self, 'test_difficulty') and self.test_difficulty is not None:
            np.save(os.path.join(output_dir, "test_difficulty.npy"), self.test_difficulty)
        
        print(f"Data saved to {output_dir}")

if __name__ == "__main__":
    # Test run (requires data/raw files to exist)
    print("Preprocessor module ready.")
