# HomeGym.fr — Studio Photo Produit

Application qui automatise la création d'images produits pour le site e-commerce **HomeGym.fr**.

## Fonctionnalités

- **Détourage automatique** du produit via intelligence artificielle (modèle U2-Net)
- **Composition réaliste** sur un template salle de sport minimaliste
- **Ombre de contact** douce et paramétrable
- **Reflet au sol** subtil pour un rendu studio
- **Ajustement colorimétrique** pour harmoniser l'éclairage
- **Interface web** intuitive avec glisser-déposer et prévisualisation temps réel
- **Export PNG/JPEG** haute qualité

## Installation

```bash
# Créer un environnement virtuel (recommandé)
python -m venv .venv
source .venv/bin/activate  # macOS / Linux

# Installer les dépendances
pip install -r requirements.txt
```

> Le premier lancement téléchargera automatiquement le modèle U2-Net (~170 Mo).

## Utilisation

### Interface web (Streamlit)

```bash
streamlit run app.py
```

L'application s'ouvre dans le navigateur. Il suffit de :

1. Glisser-déposer une photo produit (vélo, haltères, tapis de course…)
2. Ajuster la taille, position, ombre et reflet dans la barre latérale
3. Télécharger le résultat

### En ligne de commande (Python)

```python
from core.processor import process_product_image
from pathlib import Path

product = Path("example.jpg").read_bytes()
result = process_product_image(product, product_scale=1.0)
Path("output/result.png").write_bytes(result)
```

## Structure du projet

```
HomeGym/
├── app.py                 # Interface web Streamlit
├── core/
│   ├── __init__.py
│   └── processor.py       # Moteur de traitement d'image
├── template.png           # Template salle de sport HomeGym.fr
├── example.jpg            # Photo produit de test
├── output/                # Dossier de sortie
├── requirements.txt       # Dépendances Python
└── README.md
```

## Paramètres disponibles

| Paramètre | Description | Valeur par défaut |
|---|---|---|
| `product_scale` | Taille relative du produit (0.3 – 2.0) | 1.0 |
| `position_x` | Position horizontale (0.0 gauche – 1.0 droite) | 0.5 |
| `position_y` | Position verticale sur le sol (0.3 – 1.0) | 0.85 |
| `shadow_intensity` | Intensité de l'ombre (0.0 – 2.0) | 1.0 |
| `reflection` | Activer le reflet au sol | `True` |
| `output_format` | Format de sortie (`PNG` ou `JPEG`) | `PNG` |

## Technologies

- **[rembg](https://github.com/danielgatis/rembg)** – Détourage IA (U2-Net)
- **[Pillow](https://pillow.readthedocs.io/)** – Manipulation d'images
- **[NumPy](https://numpy.org/)** – Calculs matriciels
- **[Streamlit](https://streamlit.io/)** – Interface web
# replace-bg-app
