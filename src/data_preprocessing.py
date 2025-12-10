"""
Module pour le preprocessing des données du cancer du sein
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


def load_and_clean_data(filepath):
    """
    Charger et nettoyer le dataset WDBC
    
    Args:
        filepath (str): Chemin vers le fichier CSV
        
    Returns:
        pd.DataFrame: DataFrame nettoyé
    """
    # Charger les données
    df = pd.read_csv(filepath)
    
    # Afficher les informations
    print("=== CHARGEMENT DES DONNÉES ===")
    print(f"Dimensions originales: {df.shape}")
    
    # Supprimer les colonnes inutiles
    columns_to_drop = ['id', 'Unnamed: 32']
    df_clean = df.drop(columns=[col for col in columns_to_drop if col in df.columns], errors='ignore')
    
    # Encoder la variable cible
    label_encoder = LabelEncoder()
    df_clean['diagnosis_encoded'] = label_encoder.fit_transform(df_clean['diagnosis'])
    
    print(f"Dimensions nettoyées: {df_clean.shape}")
    print(f"Distribution du diagnostic: {df_clean['diagnosis'].value_counts().to_dict()}")
    
    return df_clean


def prepare_features(df):
    """
    Préparer les features pour l'entraînement
    
    Args:
        df (pd.DataFrame): DataFrame nettoyé
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    # Séparer features et target
    X = df.drop(columns=['diagnosis', 'diagnosis_encoded'])
    y = df['diagnosis_encoded']
    
    # Standardisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split train/test (70%/30%)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print("\n=== PRÉPARATION DES FEATURES ===")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train distribution: {pd.Series(y_train).value_counts().to_dict()}")
    print(f"y_test distribution: {pd.Series(y_test).value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test


def detect_outliers_iqr(data, feature):
    """
    Détecter les outliers avec la méthode IQR
    
    Args:
        data (pd.DataFrame): Données
        feature (str): Nom de la feature
        
    Returns:
        tuple: outliers, lower_bound, upper_bound
    """
    Q1 = data[feature].quantile(0.25)
    Q3 = data[feature].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = data[(data[feature] < lower_bound) | (data[feature] > upper_bound)]
    return outliers, lower_bound, upper_bound


def save_processed_data(df, X_train, X_test, y_train, y_test, output_dir='../data/processed'):
    """
    Sauvegarder les données traitées
    
    Args:
        df: DataFrame nettoyé
        X_train, X_test, y_train, y_test: Données splitées
        output_dir: Répertoire de sortie
    """
    import os
    
    # Créer les dossiers si nécessaire
    os.makedirs(output_dir, exist_ok=True)
    
    # Sauvegarder
    df.to_csv(f'{output_dir}/wdbc_cleaned.csv', index=False)
    np.save(f'{output_dir}/X_train.npy', X_train)
    np.save(f'{output_dir}/X_test.npy', X_test)
    np.save(f'{output_dir}/y_train.npy', y_train)
    np.save(f'{output_dir}/y_test.npy', y_test)
    
    print(f"✅ Données sauvegardées dans {output_dir}/")