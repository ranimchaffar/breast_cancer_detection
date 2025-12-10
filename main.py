"""
Script principal pour l'entraînement et l'évaluation des modèles
Version corrigée
"""

import numpy as np
import pandas as pd
import yaml
import sys
import os

# Ajouter le dossier src au path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Importez les bonnes fonctions
try:
    from data_preprocessing import load_and_clean_data, prepare_features
    from models import BreastCancerModels
    print("✅ Modules importés avec succès")
except ImportError as e:
    print(f"❌ Erreur d'import: {e}")
    print("Vérifiez que les fichiers existent dans le dossier src/")
    sys.exit(1)


def main():
    """Fonction principale simplifiée"""
    
    print("\n" + "="*70)
    print("SYSTÈME DE DÉTECTION DU CANCER DU SEIN")
    print("="*70)
    
    # 1. Vérifier si les données existent
    data_file = 'data/raw/data.csv'
    if not os.path.exists(data_file):
        print(f"❌ Fichier de données non trouvé: {data_file}")
        print("Veuillez placer wdbc.csv dans data/raw/")
        return
    
    # 2. Charger et préparer les données
    print("\n📊 ÉTAPE 1: CHARGEMENT DES DONNÉES")
    try:
        df = pd.read_csv(data_file)
        print(f"✅ Données chargées: {df.shape}")
        print(f"Colonnes: {df.columns.tolist()}")
    except Exception as e:
        print(f"❌ Erreur de chargement: {e}")
        return
    
    # 3. Nettoyer les données
    print("\n🧹 ÉTAPE 2: NETTOYAGE DES DONNÉES")
    try:
        # Supprimer colonnes inutiles
        df_clean = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')
        
        # Encoder la target
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        df_clean['diagnosis_encoded'] = le.fit_transform(df_clean['diagnosis'])
        
        # Séparer features et target
        X = df_clean.drop(columns=['diagnosis', 'diagnosis_encoded'])
        y = df_clean['diagnosis_encoded']
        
        print(f"✅ Données nettoyées: {X.shape}")
        print(f"Distribution: {pd.Series(y).value_counts().to_dict()}")
        
    except Exception as e:
        print(f"❌ Erreur de nettoyage: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 4. Standardisation et split
    print("\n⚙️ ÉTAPE 3: PRÉPARATION")
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )
        
        print(f"✅ Split 70%/30%")
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        
    except Exception as e:
        print(f"❌ Erreur de préparation: {e}")
        return
    
    # 5. Initialiser les modèles
    print("\n🤖 ÉTAPE 4: INITIALISATION DES MODÈLES")
    try:
        models = BreastCancerModels(input_dim=X_train.shape[1])
        print(f"✅ {len(models.models)} modèles initialisés")
    except Exception as e:
        print(f"❌ Erreur d'initialisation: {e}")
        return
    
    # 6. Entraîner les modèles
    print("\n🏋️ ÉTAPE 5: ENTRAÎNEMENT")
    try:
        training_results = models.train_all_models(X_train, y_train, verbose=True)
        print("✅ Entraînement terminé")
    except Exception as e:
        print(f"❌ Erreur d'entraînement: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 7. Évaluer les modèles
    print("\n📈 ÉTAPE 6: ÉVALUATION")
    try:
        metrics = models.evaluate_all(X_test, y_test, verbose=True)
        print("✅ Évaluation terminée")
    except Exception as e:
        print(f"❌ Erreur d'évaluation: {e}")
        return
    
    # 8. Sauvegarder
    print("\n💾 ÉTAPE 7: SAUVEGARDE")
    try:
        # Créer les dossiers
        os.makedirs('models/saved_models', exist_ok=True)
        os.makedirs('reports/figures', exist_ok=True)
        
        # Sauvegarder les modèles
        models.save_models()
        
        # Sauvegarder les résultats
        results_df = pd.DataFrame.from_dict(metrics, orient='index')
        results_df.to_csv('reports/results.csv')
        
        print("✅ Résultats sauvegardés")
        
    except Exception as e:
        print(f"⚠ Erreur de sauvegarde: {e}")
    
    print("\n" + "="*70)
    print("🎉 PIPELINE TERMINÉ AVEC SUCCÈS!")
    print("="*70)


if __name__ == "__main__":
    main()