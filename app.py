"""
HomeGym.fr – Product Image Studio
Streamlit application for automated product photo compositing.
"""

import io
from pathlib import Path

import streamlit as st
from PIL import Image

from core.processor import process_product_image, TEMPLATE_PATH

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HomeGym.fr – Studio Photo Produit",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Global */
    .block-container { padding-top: 1.5rem; }
    .stApp { background-color: #111111; }

    /* Force all main content text to be light */
    .stApp label,
    .stApp .stMarkdown p,
    .stApp .stMarkdown h5,
    .stApp .stCaption,
    .stApp .stFileUploader label {
        color: #e0e0e0 !important;
    }

    /* Header */
    .main-header {
        text-align: center;
        padding: 1rem 0 0.5rem;
    }
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        color: #f0f0f0;
    }
    .main-header h1 span.accent {
        color: #f5a623;
    }
    .main-header p {
        color: #aaa;
        font-size: 1.05rem;
        margin-top: -0.5rem;
    }

    /* Upload zone */
    .stFileUploader > div > div {
        border: 2px dashed #f5a623 !important;
        border-radius: 12px !important;
        background: #1a1a1a !important;
    }
    .stFileUploader > div > div span,
    .stFileUploader > div > div p,
    .stFileUploader > div > div small {
        color: #ccc !important;
    }

    /* Image containers */
    .image-container {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 4px 24px rgba(0,0,0,0.10);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #1e1e1e;
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h4 {
        color: #f5a623 !important;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stCheckbox label,
    [data-testid="stSidebar"] .stRadio label,
    [data-testid="stSidebar"] .stFileUploader label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #333 !important;
    }

    /* Buttons */
    .stDownloadButton > button {
        background-color: #f5a623 !important;
        color: white !important;
        font-weight: 700;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 2rem !important;
    }
    .stDownloadButton > button:hover {
        background-color: #e09510 !important;
    }

    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem 0 1rem;
        color: #666;
        font-size: 0.85rem;
    }

    /* Slider value text */
    [data-testid="stSidebar"] .stSlider [data-testid="stTickBarMin"],
    [data-testid="stSidebar"] .stSlider [data-testid="stTickBarMax"],
    [data-testid="stSidebar"] .stSlider [data-testid="stThumbValue"] {
        color: #ccc !important;
    }

    /* Radio buttons text */
    [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label span {
        color: #e0e0e0 !important;
    }

    /* Checkbox text */
    [data-testid="stSidebar"] .stCheckbox label span {
        color: #e0e0e0 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1><span class="accent">HomeGym</span>.fr — Studio Photo Produit</h1>
    <p>Importez une photo produit, ajustez les paramètres, et obtenez un visuel studio en un clic.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar — controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Paramètres")

    st.markdown("#### Type de photo")
    mode = st.radio(
        "Mode de détourage",
        options=["fond_uni", "photo_reelle"],
        format_func=lambda x: {
            "fond_uni": "Fond uni (blanc/gris)",
            "photo_reelle": "Photo réelle (salle, décor...)",
        }[x],
        index=0,
        help="Choisissez selon le type de photo importée. "
             "'Photo réelle' utilise un modèle IA plus puissant (BiRefNet) "
             "adapté aux arrière-plans complexes.",
    )
    edge_cleanup = st.checkbox(
        "Nettoyage des bords",
        value=True,
        help="Supprime les halos et pixels fantômes sur les contours.",
    )

    st.markdown("---")
    st.markdown("#### Taille & Position")
    product_scale = st.slider(
        "Taille du produit",
        min_value=0.3,
        max_value=2.0,
        value=1.0,
        step=0.05,
        help="Multiplieur de taille. 1.0 = automatique.",
    )
    position_x = st.slider(
        "Position horizontale",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
        help="0 = gauche, 0.5 = centre, 1 = droite",
    )
    position_y = st.slider(
        "Position verticale",
        min_value=0.3,
        max_value=1.0,
        value=0.85,
        step=0.01,
        help="Position sur le sol. 0.85 = posé au sol.",
    )

    st.markdown("---")
    st.markdown("#### Effets")
    shadow_intensity = st.slider(
        "Intensité de l'ombre",
        min_value=0.0,
        max_value=2.0,
        value=1.0,
        step=0.1,
    )
    reflection = st.checkbox("Reflet au sol", value=True)

    st.markdown("---")
    st.markdown("#### Export")
    output_format = st.radio(
        "Format de sortie",
        options=["PNG", "JPEG"],
        index=0,
        horizontal=True,
    )

    st.markdown("---")
    st.markdown("#### Template")
    custom_template = st.file_uploader(
        "Template personnalisé (optionnel)",
        type=["png", "jpg", "jpeg"],
        help="Remplacez le template par défaut.",
    )

# ---------------------------------------------------------------------------
# Main area — upload & preview
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Glissez-déposez une photo produit ici",
    type=["png", "jpg", "jpeg", "webp"],
    help="Formats acceptés : PNG, JPG, JPEG, WebP",
)

if uploaded_file is not None:
    product_bytes = uploaded_file.read()

    # Show original
    col_orig, col_result = st.columns(2)

    with col_orig:
        st.markdown("##### Photo originale")
        st.image(product_bytes, use_container_width=True)

    # Process
    with st.spinner("Détourage et composition en cours..."):
        template_path = None
        if custom_template is not None:
            # Save temp custom template
            tmp_path = Path("/tmp/homegym_custom_template.png")
            tmp_path.write_bytes(custom_template.read())
            template_path = tmp_path

        result_bytes = process_product_image(
            product_bytes=product_bytes,
            template_path=template_path,
            product_scale=product_scale,
            position_x=position_x,
            position_y=position_y,
            shadow_intensity=shadow_intensity,
            reflection=reflection,
            output_format=output_format,
            mode=mode,
            edge_cleanup=edge_cleanup,
        )

    with col_result:
        st.markdown("##### Résultat studio")
        st.image(result_bytes, use_container_width=True)

    # Download
    ext = "png" if output_format == "PNG" else "jpg"
    file_name = f"homegym_{uploaded_file.name.rsplit('.', 1)[0]}.{ext}"

    st.markdown("---")
    col_dl, col_info = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label=f"Télécharger le résultat (.{ext})",
            data=result_bytes,
            file_name=file_name,
            mime=f"image/{ext}",
        )
    with col_info:
        result_img = Image.open(io.BytesIO(result_bytes))
        w, h = result_img.size
        size_kb = len(result_bytes) / 1024
        st.caption(
            f"Dimensions : {w} x {h} px  —  "
            f"Poids : {size_kb:.0f} Ko  —  "
            f"Format : {output_format}"
        )

else:
    # Show the template as a preview
    st.markdown("---")
    st.markdown("##### Aperçu du template")
    st.image(str(TEMPLATE_PATH), use_container_width=True, caption="Template HomeGym.fr – le produit sera placé sur le tapis")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("""
<div class="footer">
    HomeGym.fr — Studio Photo Produit &middot; Propulsé par rembg + Pillow + Streamlit
</div>
""", unsafe_allow_html=True)
