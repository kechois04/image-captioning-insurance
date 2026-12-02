# Computer Vision & Réalité Augmentée pour l'Expertise en Assurance Dommages

> Projet de stage 2A (Génie Informatique — EMI Rabat) réalisé chez **AILand** pour le produit **ExpertAI**.  
> Automatisation de l'inspection de sinistres immobiliers : classification des dommages muraux par Deep Learning, étude de faisabilité sur les types de peinture et mesure de surfaces endommagées par ARCore sur Android.

---

## Vue d'ensemble du projet

Lors d'un constat d'assurance habitation, l'expert doit identifier visuellement la nature du dommage mural, qualifier le revêtement et mesurer la surface touchée. Ce dépôt regroupe les modules développés durant le stage pour automatiser cette chaîne :

1. **Classification des dommages muraux (PyTorch / ResNet18)**  
   Pipeline complet du Machine Learning classique (HOG + LBP + HSV) jusqu'au Transfer Learning par CNN (`MobileNetV2`, `ResNet18`, `EfficientNet-B0`), intégrant la gestion du *domain shift* (données web vs photos terrain) et une redéfinition sémantique en **4 classes** (`cracks`, `intact`, `paint_peeling`, `water_damage`).
2. **Interface Web de démonstration (`damage_ui/`)**  
   Application Flask + HTML/JS permettant d'importer une photo de mur et d'obtenir en temps réel la classe prédite et les probabilités associées.
3. **Étude de faisabilité — Classification des peintures murales**  
   Benchmark ML classique et CNN sur 4 types de peinture utilisés au Maroc (`glycero`, `vinylique`, `stucco`, `khayal`), concluant sur les limites physiques de la reconnaissance visuelle sur photo smartphone seule.
4. **Application Android de mesure en Réalité Augmentée (`ARCoreTest/`)**  
   Application Android native (Java + Google ARCore SDK 1.51.0 + OpenGL ES) permettant de mesurer des **distances** (2 points) et des **surfaces polygonales** ($N$ points) directement sur le flux caméra avec overlay AR et guidage contextuel.
5. **Rapport de stage (`rapport/`)**  
   Rapport complet au format PDF et figures associées.

---

## Structure du dépôt

```text
ImageCap/
├── README.md                          # Présentation générale du projet
├── .gitignore                         # Règles d'exclusion (poids .pth, données brutes, builds)
│
├── data/
│   └── raw/
│       └── last_data/                 # Dataset final nettoyé (622 images, 4 classes)
│           ├── cracks/                # Fissures (158 images)
│           ├── intact/                # Mur intact (155 images)
│           ├── paint_peeling/         # Décollement / écaillage de peinture (156 images)
│           └── water_damage/          # Dégât des eaux / humidité (153 images)
│
├── damage_ui/                         # Interface Web Flask d'inférence (prototype 3 classes)
│   ├── app.py                         # Backend Flask + chargement ResNet18
│   ├── index.html                     # Interface drag & drop
│   ├── requirements.txt               # Dépendances Python
│   └── README.md                      # Instructions de lancement de l'UI
│
├── ARCoreTest/                        # Application Android ARCore (Java / Gradle)
│   ├── app/src/main/java/com/test/arcore/
│   │   ├── MainActivity.java          # Session ARCore, Hit-Test, Modes Distance & Surface, guidage
│   │   ├── OverlayView.java           # Rendu 2D des points, segments, polygone et badge résultat
│   │   ├── BackgroundRenderer.java    # Rendu caméra OpenGL ES
│   │   ├── DisplayRotationHelper.java # Gestion rotation écran
│   │   └── CameraPermissionHelper.java
│   ├── app/src/main/res/layout/activity_main.xml
│   ├── setup.ps1                      # Script d'installation SDK Android + build APK (Windows)
│   └── README.md                      # Documentation détaillée du module AR
│
├── rapport/                           # Rapport final et illustrations
│   ├── rapport_stage.pdf              # Rapport de stage complet
│   └── *.png                          # Matrices de confusion, courbes, schémas
│
├── outputs/                           # Résultats CSV et graphiques des benchmarks ML
│
├── # --- Scripts Python & Notebooks d'expérimentation ---
├── benchmark_damage.py                # Benchmark ML classique (dommages : HOG + LBP + HSV)
├── benchmark_cnn_damage.py            # Benchmark CNN en Python (MobileNetV2, ResNet18, EfficientNet-B0)
├── benchmark_paint.py                 # Benchmark ML classique (peintures)
├── cnn_benchmark_v3.ipynb             # Notebook Colab final (4 classes redéfinies + test terrain)
├── cnn_benchmark_4classes.ipynb       # Notebook Colab 4 classes (avant redéfinition sémantique)
├── cnn_benchmark mixed.ipynb          # Notebook Colab mix-training (données web + client)
├── cnn_client_only_colab.ipynb        # Test few-shot sur données client uniquement
├── error_analysis_damage.ipynb        # Analyse détaillée des erreurs de classification
├── cnn_benchmark_paint.ipynb          # Notebook Colab CNN pour les types de peinture
├── paint_cnn_colab_optimized.ipynb    # Variante optimisée pour la classification peinture
├── cnn_paint_classification.ipynb     # Premiers essais CNN peinture
├── normalize_images.py                # Conversion et normalisation du format des images
├── download_images.py                 # Script de collecte d'images
└── extract_and_classify.py            # Extraction d'images depuis les rapports DOCX clients
```

---

## Résultats principaux

### 1. Classification des dommages muraux
| Étape | Approche | Données | Performance |
|---|---|---|---|
| Baseline ML classique | Random Forest (HOG + LBP + HSV) | Dataset intermédiaire (3 classes) | 86,7 % accuracy / 86,7 % F1 |
| Passage au Deep Learning | ResNet18 (Transfer Learning) | Données web + client (*mix-training*) | 96,3 % F1 (avant redéfinition) |
| **Modèle final** | **ResNet18 (4 classes redéfinies)** | **`data/raw/last_data/` (622 images)** | **98,4 % F1-score** |

> La redéfinition sémantique de `humidity` / `peeling_spalling` vers `water_damage` / `paint_peeling` a permis d'éliminer la principale source de confusion entre cause et symptôme visuel.

### 2. Faisabilité sur les types de peinture
- **Classes étudiées :** `glycero`, `vinylique`, `stucco`, `khayal` (849 images).
- **ML Classique :** plafond autour de **52,7 %** de F1 en validation croisée (`benchmark_paint.py`).
- **Deep Learning :** maximum à **67,6 %** d'accuracy avec MobileNetV2 (non viable en production sur photo smartphone seule, les finitions mates/satinées étant visuellement très proches sans mesure de brillance ou contexte d'éclairage contrôlé).

### 3. Mesure AR sur mobile (`ARCoreTest/`)
- **Mode Distance :** calcul euclidien 3D entre 2 ancres ARCore (en `cm` / `m`).
- **Mode Surface :** polygone jusqu'à 10 sommets projeté dans le plan moyen (calcul d'aire par formule de Shoelace en `cm²` / `m²`).
- **Fiabilisation terrain :** filtrage des points > 3,5 m, lissage sur 10 frames, machine à états de guidage contextuel et contrôle des points caractéristiques (*feature points*).
- **Précision mesurée sur le terrain :** erreur moyenne de **1,3 %** en distance et **2,0 %** en surface.

---

## Démarrage rapide

### Lancer l'interface Web (`damage_ui/`)
1. Placer le fichier de poids entraîné (`resnet18_damage.pth`) dans `damage_ui/` (sans ce fichier, l'app démarre en mode démo).
2. Installer les dépendances et démarrer le serveur Flask :
   ```bash
   cd damage_ui
   pip install -r requirements.txt
   python app.py
   ```
3. Ouvrir **http://localhost:5000** dans un navigateur.

### Compiler l'application Android (`ARCoreTest/`)
- Ouvrir `ARCoreTest/` dans **Android Studio** ou exécuter sous Windows :
  ```powershell
  cd ARCoreTest
  powershell -ExecutionPolicy Bypass -File setup.ps1
  ```
- Tester sur un smartphone Android certifié ARCore (Android 7.0+ / API 24+, *Google Play Services for AR* installé).

---

## Documentation complémentaire
- Rapport complet : [`rapport/rapport_stage.pdf`](rapport/rapport_stage.pdf)
- Détails de l'interface web : [`damage_ui/README.md`](damage_ui/README.md)
- Détails du module ARCore : [`ARCoreTest/README.md`](ARCoreTest/README.md)
