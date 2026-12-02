# ARCoreTest — Prototype de mesure AR

Application Android de test validant les capacités du SDK **ARCore (Google)**
comme base technique pour la **mesure de surfaces endommagées** dans le cadre
de constats d'assurance automatisés.

> Projet de stage 2A — ImageCap | Juillet 2026

---

## Contexte

L'application finale visée doit permettre à un constateur d'assurance de
photographier et **mesurer automatiquement la surface d'un dommage** (pare-choc,
façade, toiture…) depuis un smartphone Android. Ce prototype valide la
faisabilité technique de la couche AR avant tout développement métier.

---

## Ce que valide ce prototype

| Fonctionnalité | Statut |
|---|---|
| Session ARCore + tracking visuel-inertiel | ✅ |
| Affichage flux caméra passthrough (OpenGL ES 2.0) | ✅ |
| Détection de plans horizontaux et verticaux | ✅ |
| Hit-test : tap écran → position 3D réelle | ✅ |
| Mesure de distance entre 2 points (en cm) | ✅ |
| Compatibilité Galaxy S8+ (Android 9, ARCore certifié) | ✅ |

---

## Architecture

```
app/src/main/
├── AndroidManifest.xml            # Permissions caméra + meta-data ARCore
├── java/com/test/arcore/
│   ├── MainActivity.java          # Session ARCore, rendu GL, tap-to-measure
│   ├── BackgroundRenderer.java    # Quad plein écran texturé (caméra OES)
│   ├── DisplayRotationHelper.java # Synchronisation rotation écran / session
│   └── CameraPermissionHelper.java
├── assets/shaders/
│   ├── background.vert            # Vertex shader (NDC → position)
│   └── background.frag            # Fragment shader (samplerExternalOES)
└── res/
    ├── layout/activity_main.xml   # GLSurfaceView + overlay texte
    └── values/strings.xml
```

**SDK utilisé :** `com.google.ar:core:1.51.0`
**minSdk :** 24 (Android 7.0) | **targetSdk :** 34 (Android 14)
**Gradle :** 8.13 | **AGP :** 8.5.0 | **Java :** 17+

---

## Comment tester

### Prérequis
- Appareil Android **certifié ARCore** → [liste officielle](https://developers.google.com/ar/devices)
- Android 7.0 minimum
- **Google Play Services for AR** installé (proposé automatiquement au 1er lancement)
- Débogage USB activé (ou installation via l'APK partagé)

### Utilisation
1. Lancer l'app et autoriser l'accès caméra
2. Bouger lentement le téléphone vers le sol jusqu'à `Tracking : TRACKING`
3. Continuer à bouger pour faire passer `Plans détectés` à 1 ou plus
4. **Taper 2 points** sur une zone détectée → la distance s'affiche en cm
5. Un 3e tap remet les points à zéro pour une nouvelle mesure

### Build depuis le code source

```powershell
# Windows — depuis le dossier ARCoreTest\
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Le script télécharge les Android Command Line Tools, installe le SDK Android 34,
et compile l'APK debug. Voir [`setup.ps1`](setup.ps1) pour le détail.

**Prérequis build :** Java 25 (JDK installé), connexion internet (premier build)

---

## Limitations connues et perspectives

### Limitations actuelles
- Le **hit-test échoue** si l'utilisateur tape sur une zone que ARCore n'a pas
  encore mappée (surface lisse, non texturée, hors champ)
- **Mesure de surface** (aire) non encore implémentée — seulement la distance
- Compatibilité **uniquement sur appareils certifiés ARCore** (pas Oppo A58, etc.)
- Pas de visualisation des plans détectés (seulement du texte)

### Court terme (1–4 semaines)
- **Instant Placement API** → tap fonctionne partout immédiatement
- **`TrackingFailureReason`** → messages d'erreur explicites pour l'utilisateur
- **Visualisation des plans** (polygones colorés en overlay)
- **Mesure de surface par polygone** (N points + Shoelace formula)

### Moyen terme (1–3 mois)
- **Depth API (ML)** → détection sur surfaces lisses, murs blancs, sols brillants
- **Fallback objet de référence** (carte bancaire + OpenCV) pour appareils non certifiés
- **Segmentation automatique** du dommage (SAM lite / DeepLabV3 TFLite)
- **Export** JSON + rapport PDF de constat

---

## Structure du repo

```
ImageCap/
├── ARCoreTest/          ← ce dossier : prototype mesure AR
├── benchmark.py         ← benchmarks modèles de classification
├── rapport_*.tex        ← rapports LaTeX
└── outputs/             ← résultats benchmarks
```

---

## Références
- [ARCore SDK pour Android](https://developers.google.com/ar/develop/java/quickstart)
- [Exemple officiel hello_ar_java (Google)](https://github.com/google-ar/arcore-android-sdk/tree/master/samples/hello_ar_java)
- [ARCore Depth API](https://developers.google.com/ar/develop/java/depth/overview)
- [Appareils compatibles ARCore](https://developers.google.com/ar/devices)
