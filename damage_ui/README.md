# 🏚️ Damage UI — Interface de Classification des Dommages

Interface web pour classifier les dommages de bâtiments (fissures, humidité, écaillage) via le modèle **ResNet18** entraîné avec PyTorch.

## 📁 Structure
```
damage_ui/
├── app.py               ← Serveur Flask (backend)
├── index.html           ← Interface web (frontend)
├── requirements.txt     ← Dépendances Python
├── resnet18_damage.pth  ← ⚠️ À copier ici depuis Google Colab
└── README.md
```

## ⚙️ Installation

```bash
cd damage_ui
pip install -r requirements.txt
```

## 🔑 Étape importante : récupérer le modèle depuis Colab

Dans Google Colab, à la fin de l'entraînement, exécutez cette cellule pour sauvegarder le modèle :

```python
# Dans votre notebook Colab, après l'entraînement
# Cherchez le modèle resnet18 dans la liste results
for name, model, history in results:
    if name == "resnet18":
        torch.save(model.state_dict(), "resnet18_damage.pth")
        from google.colab import files
        files.download("resnet18_damage.pth")
        break
```

Placez ensuite le fichier `resnet18_damage.pth` dans ce dossier (`damage_ui/`).

## 🚀 Lancement

```bash
python app.py
```

Puis ouvrez votre navigateur à : **http://localhost:5000**

> **Note :** Si le fichier `.pth` est absent, l'application démarre en **mode démo** avec des poids aléatoires (les prédictions ne seront pas significatives).

## 🎯 Utilisation

1. Glissez-déposez (drag & drop) une photo de mur ou de toit, ou cliquez pour parcourir.
2. Le modèle analyse l'image et affiche :
   - La **classe détectée** (Fissures / Humidité / Écaillage)
   - Le **pourcentage de confiance**
   - Les probabilités pour les **3 classes**
