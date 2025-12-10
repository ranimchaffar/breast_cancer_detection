"""
Module d'implémentation des modèles pour la détection du cancer du sein
Version corrigée - Compatible avec Python 3.14
"""

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import time
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class BreastCancerModels:
    """Classe principale pour gérer tous les modèles (sans TensorFlow)"""
    
    def __init__(self, input_dim=None, random_state=42):
        """
        Initialisation des modèles selon les hyperparamètres de l'article
        """
        self.random_state = random_state
        self.models = {}
        self.training_times = {}
        self.train_accuracies = {}
        
        # Initialiser les modèles selon les hyperparamètres du Tableau 1
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialiser les modèles avec les hyperparamètres exacts de l'article"""
        
        print("=== INITIALISATION DES MODÈLES ===")
        print("Hyperparamètres selon l'article (Tableau 1)")
        
        # 1. Linear Regression (avec SGD) - Batch Size: 128, Epochs: 3000, LR: 1e-3
        self.models['linear_regression'] = SGDClassifier(
            loss='squared_error',
            learning_rate='constant',
            eta0=0.001,
            max_iter=3000,
            tol=1e-3,
            random_state=self.random_state,
            verbose=0
        )
        
        # 2. Multilayer Perceptron (MLP) - Batch Size: 128, Architecture: 500-500-500, Epochs: 3000, LR: 1e-2
        self.models['mlp'] = MLPClassifier(
            hidden_layer_sizes=(500, 500, 500),
            activation='relu',
            solver='sgd',
            learning_rate='constant',
            learning_rate_init=0.01,
            max_iter=3000,
            batch_size=128,
            random_state=self.random_state,
            verbose=0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50
        )
        
        # 3. Nearest Neighbor - L1 (Manhattan) - Norm: L1, Epochs: 1
        self.models['nn_l1'] = KNeighborsClassifier(
            n_neighbors=5,
            metric='manhattan',
            n_jobs=-1,
            weights='distance'
        )
        
        # 4. Nearest Neighbor - L2 (Euclidean) - Norm: L2, Epochs: 1
        self.models['nn_l2'] = KNeighborsClassifier(
            n_neighbors=5,
            metric='euclidean',
            n_jobs=-1,
            weights='distance'
        )
        
        # 5. Softmax Regression - Batch Size: 128, Epochs: 3000, LR: 1e-3
        self.models['softmax'] = SGDClassifier(
            loss='log_loss',
            learning_rate='constant',
            eta0=0.001,
            max_iter=3000,
            tol=1e-3,
            random_state=self.random_state,
            verbose=0
        )
        
        # 6. Support Vector Machine (SVM) - Batch Size: 128, Epochs: 3000, LR: 1e-3, Norm: L2, C=5
        self.models['svm'] = SVC(
            C=5.0,
            kernel='linear',
            random_state=self.random_state,
            verbose=0,
            max_iter=3000
        )
        
        print(f"\n✅ {len(self.models)} modèles initialisés avec succès")
    
    def _get_model_params(self, model_name):
        """Retourner les paramètres d'un modèle spécifique"""
        params_map = {
            'linear_regression': 'batch_size=128, epochs=3000, lr=1e-3',
            'mlp': 'batch_size=128, architecture=500-500-500, epochs=3000, lr=1e-2',
            'nn_l1': 'norm=L1 (Manhattan), epochs=1',
            'nn_l2': 'norm=L2 (Euclidean), epochs=1',
            'softmax': 'batch_size=128, epochs=3000, lr=1e-3',
            'svm': 'batch_size=128, epochs=3000, lr=1e-3, norm=L2, C=5'
        }
        return params_map.get(model_name, 'Paramètres par défaut')
    
    def train_all_models(self, X_train, y_train, verbose=True):
        """
        Entraîner tous les modèles
        
        Args:
            X_train: Données d'entraînement
            y_train: Labels d'entraînement
            verbose: Afficher les détails
        """
        if verbose:
            print("\n" + "="*50)
            print("ENTRAÎNEMENT DES MODÈLES")
            print("="*50)
        
        for name, model in self.models.items():
            if verbose:
                print(f"\n--- {name.upper()} ---")
            
            start_time = time.time()
            
            try:
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                
                train_accuracy = model.score(X_train, y_train)
                
                self.training_times[name] = training_time
                self.train_accuracies[name] = train_accuracy
                
                if verbose:
                    print(f"Temps: {training_time:.2f}s | Train Accuracy: {train_accuracy:.4f}")
                    
            except Exception as e:
                if verbose:
                    print(f"Erreur: {str(e)}")
                self.training_times[name] = 0
                self.train_accuracies[name] = 0
        
        if verbose:
            print("\n✅ ENTRAÎNEMENT TERMINÉ")
        
        return self.training_times
    
    def predict_all(self, X_test):
        """Faire des prédictions avec tous les modèles"""
        predictions = {}
        
        for name, model in self.models.items():
            try:
                predictions[name] = model.predict(X_test)
            except Exception as e:
                print(f"Erreur de prédiction pour {name}: {str(e)}")
                predictions[name] = None
        
        return predictions
    
    def evaluate_all(self, X_test, y_test, verbose=True):
        """
        Évaluer tous les modèles
        
        Args:
            X_test: Données de test
            y_test: Labels de test
            verbose: Afficher les détails
        """
        predictions = self.predict_all(X_test)
        metrics = {}
        
        if verbose:
            print("\n" + "="*50)
            print("ÉVALUATION DES MODÈLES")
            print("="*50)
        
        for name, y_pred in predictions.items():
            if y_pred is None:
                continue
            
            accuracy = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)
            
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
            else:
                tn, fp, fn, tp = 0, 0, 0, 0
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
            
            metrics[name] = {
                'accuracy': accuracy,
                'confusion_matrix': cm,
                'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
                'tpr': tpr, 'tnr': tnr, 'fpr': fpr, 'fnr': fnr,
                'training_time': self.training_times.get(name, 0)
            }
            
            if verbose:
                print(f"\n{name.upper()}:")
                print(f"  Accuracy: {accuracy:.4f}")
                print(f"  TPR: {tpr:.4f}, TNR: {tnr:.4f}")
                print(f"  FPR: {fpr:.4f}, FNR: {fnr:.4f}")
        
        return metrics
    
    def save_models(self, directory='../models/saved_models'):
        """Sauvegarder tous les modèles"""
        os.makedirs(directory, exist_ok=True)
        
        print(f"\n💾 Sauvegarde des modèles dans: {directory}")
        for name, model in self.models.items():
            model_path = os.path.join(directory, f'{name}.joblib')
            joblib.dump(model, model_path)
            print(f"  ✓ {name}.joblib")

 
def compare_with_article_results(metrics):
    """
    Comparer nos résultats avec ceux de l'article
    """
    import pandas as pd
    
    # Résultats de l'article (Tableau 2)
    article_results = {
        'linear_regression': {'accuracy': 0.9609, 'tpr': 1.0000, 'tnr': 0.8980},
        'mlp': {'accuracy': 0.9904, 'tpr': 0.9921, 'tnr': 0.9873},
        'nn_l1': {'accuracy': 0.9357, 'tpr': 0.9346, 'tnr': 0.9375},
        'nn_l2': {'accuracy': 0.9474, 'tpr': 0.9720, 'tnr': 0.9063},
        'softmax': {'accuracy': 0.9766, 'tpr': 1.0000, 'tnr': 0.9423},
        'svm': {'accuracy': 0.9609, 'tpr': 0.9753, 'tnr': 0.9362}
    }
    
    comparison = []
    for model_name, metric in metrics.items():
        if model_name in article_results:
            our_acc = metric['accuracy']
            our_tpr = metric['tpr']
            our_tnr = metric['tnr']
            
            art_acc = article_results[model_name]['accuracy']
            art_tpr = article_results[model_name]['tpr']
            art_tnr = article_results[model_name]['tnr']
            
            comparison.append({
                'Model': model_name,
                'Our_Accuracy': our_acc,
                'Article_Accuracy': art_acc,
                'Diff_Accuracy': our_acc - art_acc
            })
    
    return pd.DataFrame(comparison)

def get_model_config():
    """
    Retourner la configuration des hyperparamètres
    
    Returns:
        dict: Configuration des hyperparamètres
    """
    config = {
        'linear_regression': {
            'batch_size': 128,
            'epochs': 3000,
            'learning_rate': 0.001,
            'loss': 'squared_error'
        },
        'mlp': {
            'batch_size': 128,
            'hidden_layers': [500, 500, 500],
            'activation': 'relu',
            'dropout_rate': None,
            'epochs': 3000,
            'learning_rate': 0.01
        },
        'nn_l1': {
            'n_neighbors': 5,
            'metric': 'manhattan',
            'weights': 'distance',
            'epochs': 1
        },
        'nn_l2': {
            'n_neighbors': 5,
            'metric': 'euclidean',
            'weights': 'distance',
            'epochs': 1
        },
        'softmax': {
            'batch_size': 128,
            'epochs': 3000,
            'learning_rate': 0.001,
            'loss': 'log_loss'
        },
        'svm': {
            'batch_size': 128,
            'epochs': 3000,
            'learning_rate': 0.001,
            'C': 5.0,
            'kernel': 'linear'
        }
    }
    
    return config