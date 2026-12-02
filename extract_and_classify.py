"""
extract_and_classify.py
-----------------------
Extrait et classe les photos des rapports d'assurance DOCX selon le type de peinture.

Catégories de sortie :
  glycero/        -> peinture glycérophtalique uniquement
  vinylique/      -> peinture vinylique uniquement
  stucco/         -> stucco uniquement
  khayal/         -> khayal uniquement
  mixte/          -> plusieurs types détectés dans le même rapport
  non_classifie/  -> aucun type détecté

Usage : python extract_and_classify.py
"""

import zipfile
import os
import re
import csv
import sys
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter

# Force UTF-8 sur la console Windows pour éviter UnicodeEncodeError
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ─── Configuration ─────────────────────────────────────────────────────────────
INPUT_DIR  = r"E:\Nouveau dossier\Docs\Cycle\STAGE\2A\ImageCap\2307\dégats des eaux_Anonymises\dégats des eaux_Anonymises"
OUTPUT_DIR = r"E:\Nouveau dossier\Docs\Cycle\STAGE\2A\ImageCap\2307\photos_classifiees"
CSV_OUTPUT = os.path.join(OUTPUT_DIR, "rapport_classification.csv")
MAX_WORKERS = 6  # threads parallèles

# Extensions d'images à extraire (on exclut les .gif souvent logo/signature)
IMAGE_EXTENSIONS = {'.jpeg', '.jpg', '.png', '.bmp', '.tiff', '.tif'}

# ─── Patterns de détection des types de peinture ──────────────────────────────
PAINT_PATTERNS = {
    'glycero'   : re.compile(r'glyc[eé]ro', re.IGNORECASE),
    'vinylique' : re.compile(r'vinyl', re.IGNORECASE),
    'stucco'    : re.compile(r'stucc', re.IGNORECASE),
    'khayal'    : re.compile(r'kha[yi]', re.IGNORECASE),
}

# ─── Catégories de sortie ─────────────────────────────────────────────────────
CATEGORIES = ['glycero', 'vinylique', 'stucco', 'khayal', 'mixte', 'non_classifie']

# ──────────────────────────────────────────────────────────────────────────────

def extract_text_from_docx(docx_path):
    """Extrait le texte brut du document XML sans dépendances externes."""
    try:
        with zipfile.ZipFile(docx_path, 'r') as z:
            with z.open('word/document.xml') as f:
                content = f.read().decode('utf-8', errors='replace')
        text = re.sub(r'<[^>]+>', ' ', content)
        text = re.sub(r'\s+', ' ', text)
        return text
    except Exception:
        return ""


def detect_paint_types(text):
    """Retourne la liste des types de peinture détectés dans le texte."""
    detected = []
    for paint_type, pattern in PAINT_PATTERNS.items():
        if pattern.search(text):
            detected.append(paint_type)
    return detected


def classify(detected_types):
    """Détermine la catégorie de destination."""
    if len(detected_types) == 0:
        return 'non_classifie'
    elif len(detected_types) == 1:
        return detected_types[0]
    else:
        return 'mixte'


def get_image_files_from_docx(z):
    """Retourne la liste des fichiers image (nom interne) dans le ZIP ouvert."""
    return [
        name for name in z.namelist()
        if name.startswith('word/media/')
        and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
    ]


def process_report(docx_filename):
    """
    Traite un rapport : détecte le type de peinture, extrait et copie les images.
    Retourne un dict résumant le traitement.
    """
    docx_path   = os.path.join(INPUT_DIR, docx_filename)
    report_name = os.path.splitext(docx_filename)[0]  # ex: "report_1"

    result = {
        'fichier'        : docx_filename,
        'types_detectes' : '',
        'categorie'      : '',
        'nb_images'      : 0,
        'statut'         : 'OK',
        'erreur'         : '',
    }

    try:
        with zipfile.ZipFile(docx_path, 'r') as z:
            # 1. Texte + détection
            try:
                with z.open('word/document.xml') as f:
                    content = f.read().decode('utf-8', errors='replace')
                text = re.sub(r'<[^>]+>', ' ', content)
                text = re.sub(r'\s+', ' ', text)
            except Exception:
                text = ""

            detected = detect_paint_types(text)
            category = classify(detected)
            result['types_detectes'] = ', '.join(detected) if detected else 'aucun'
            result['categorie']      = category

            # 2. Liste des images
            image_files = get_image_files_from_docx(z)
            result['nb_images'] = len(image_files)

            if not image_files:
                result['statut'] = 'SANS_IMAGE'
                return result

            # 3. Copie des images vers le dossier de destination
            dest_dir = os.path.join(OUTPUT_DIR, category)
            for img_internal_path in image_files:
                img_ext         = os.path.splitext(img_internal_path)[1].lower()
                img_basename    = os.path.basename(img_internal_path)
                img_name_no_ext = os.path.splitext(img_basename)[0]
                dest_filename   = f"{report_name}_{img_name_no_ext}{img_ext}"
                dest_path       = os.path.join(dest_dir, dest_filename)

                img_data = z.read(img_internal_path)
                with open(dest_path, 'wb') as out_f:
                    out_f.write(img_data)

    except Exception as e:
        result['statut'] = 'ERREUR'
        result['erreur'] = str(e)

    return result


def print_progress(current, total, prefix=''):
    bar_length = 40
    filled     = int(bar_length * current / total) if total else 0
    bar        = '█' * filled + '░' * (bar_length - filled)
    percent    = current / total * 100 if total else 0
    sys.stdout.write(f'\r{prefix} [{bar}] {percent:5.1f}% ({current}/{total})')
    sys.stdout.flush()


def main():
    # ── Préparation des dossiers de destination ──────────────────────────────
    print(f"Creation des dossiers de destination dans :\n   {OUTPUT_DIR}\n")
    for cat in CATEGORIES:
        os.makedirs(os.path.join(OUTPUT_DIR, cat), exist_ok=True)

    # ── Collecte des fichiers DOCX ───────────────────────────────────────────
    docx_files = sorted(
        [f for f in os.listdir(INPUT_DIR) if f.lower().endswith('.docx')],
        key=lambda x: int(re.search(r'\d+', x).group())
    )
    total = len(docx_files)
    print(f"{total} fichiers DOCX trouves.\n")

    # ── Traitement parallèle ─────────────────────────────────────────────────
    results = []
    done    = 0
    errors  = 0

    print("Extraction et classification en cours...\n")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_report, f): f for f in docx_files}
        for future in as_completed(futures):
            res = future.result()
            results.append(res)
            done += 1
            if res['statut'] == 'ERREUR':
                errors += 1
            print_progress(done, total, prefix='Progression')

    print()

    # ── Écriture du CSV ───────────────────────────────────────────────────────
    print(f"\nGeneration du rapport CSV : {CSV_OUTPUT}")
    fieldnames    = ['fichier', 'types_detectes', 'categorie', 'nb_images', 'statut', 'erreur']
    results_sorted = sorted(results, key=lambda r: int(re.search(r'\d+', r['fichier']).group()))
    with open(CSV_OUTPUT, 'w', newline='', encoding='utf-8-sig') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_sorted)

    # ── Statistiques finales ─────────────────────────────────────────────────
    print("\n" + "="*55)
    print("TERMINE - Statistiques par categorie :")
    print("="*55)
    cat_counter = Counter(r['categorie'] for r in results)
    img_by_cat  = {}
    for r in results:
        img_by_cat[r['categorie']] = img_by_cat.get(r['categorie'], 0) + r['nb_images']

    for cat in CATEGORIES:
        nb_reports = cat_counter.get(cat, 0)
        nb_imgs    = img_by_cat.get(cat, 0)
        print(f"  {cat:<20} : {nb_reports:>4} rapports | {nb_imgs:>5} photos")

    total_imgs = sum(r['nb_images'] for r in results)
    print("-"*55)
    print(f"  {'TOTAL':<20} : {total:>4} rapports | {total_imgs:>5} photos")
    if errors:
        print(f"\n  ATTENTION : {errors} erreur(s) - voir colonne 'erreur' dans le CSV")
    print(f"\nRapport complet : {CSV_OUTPUT}")


if __name__ == '__main__':
    main()
