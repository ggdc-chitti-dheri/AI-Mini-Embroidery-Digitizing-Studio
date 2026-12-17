import io
import os
import textwrap
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

try:
    from streamlit_drawable_canvas import st_canvas
except Exception:
    st_canvas = None

try:
    import requests
except Exception:
    requests = None


st.set_page_config(page_title="Mini Embroidery Digitizing Studio", page_icon="🧵", layout="wide")

FABRICS = [
    "Cotton", "Silk", "Velvet", "Lawn", "Chiffon",
    "Linen", "Denim", "Khaddar", "Organza"
]
FABRIC_COLORS = {
    "Cotton": "#f4ead8", "Silk": "#f5e8ef", "Velvet": "#173f35",
    "Lawn": "#e5f0d9", "Chiffon": "#f7f0e6", "Linen": "#d9c6a3",
    "Denim": "#52799b", "Khaddar": "#c8b99f", "Organza": "#e8e0f0"
}


def hex_rgb(value):
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def make_blank_design(width=700, height=450):
    return Image.new("RGBA", (width, height), (255, 255, 255, 0))


def canvas_image(canvas_result):
    if canvas_result is None or canvas_result.image_data is None:
        return None
    arr = np.asarray(canvas_result.image_data).astype("uint8")
    if arr.ndim != 3 or arr.shape[2] < 4:
        return None
    img = Image.fromarray(arr, "RGBA")
    alpha = img.getchannel("A")
    if alpha.getbbox() is None:
        return None
    return img


def remove_white_background(img):
    rgba = img.convert("RGBA")
    data = np.array(rgba)
    rgb = data[:, :, :3]
    near_white = np.all(rgb > 242, axis=2)
    data[near_white, 3] = 0
    return Image.fromarray(data, "RGBA")


def embroidery_effect(source, thread_color="#b8860b", thickness=3):
    """Create a visual embroidery-style rendering; this is not machine stitch digitization."""
    img = source.convert("RGBA")
    alpha = img.getchannel("A")
    if alpha.getbbox() is None:
        return img

    # Build a clear line mask from the artwork's visible content.
    gray = img.convert("RGB").convert("L")
    gray = ImageEnhance.Contrast(gray).enhance(2.2)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges = edges.point(lambda p: 255 if p > 35 else 0)
    content = alpha.point(lambda p: 255 if p > 20 else 0)
    mask = Image.fromarray(np.maximum(np.array(edges), np.array(content)), "L")
    mask = mask.filter(ImageFilter.MaxFilter(3 if thickness < 4 else 5))

    color = hex_rgb(thread_color)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    pixels = np.zeros((img.height, img.width, 4), dtype=np.uint8)
    m = np.array(mask) > 0
    yy, xx = np.indices(m.shape)
    # Fine diagonal highlights create a thread-like appearance.
    highlight = ((xx + yy) % 7 < 2) & m
    pixels[m] = (*color, 255)
    lighter = tuple(min(255, int(c * 1.28 + 20)) for c in color)
    pixels[highlight] = (*lighter, 255)
    layer = Image.fromarray(pixels, "RGBA")
    shadow = Image.new("RGBA", img.size, (30, 20, 10, 0))
    shadow.putalpha(mask.filter(ImageFilter.GaussianBlur(2)).point(lambda p: int(p * 0.35)))
    result = Image.alpha_composite(shadow, layer)
    return result


def fabric_preview(design, fabric, fabric_color, thread_color, placement):
    width, height = 900, 600
    base_color = hex_rgb(fabric_color)
    bg = Image.new("RGB", (width, height), base_color)
    draw = ImageDraw.Draw(bg, "RGBA")

    # Subtle fabric grain.
    arr = np.array(bg).astype(np.int16)
    rng = np.random.default_rng(9)
    noise = rng.normal(0, 3.0, (height, width, 1))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    bg = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(bg, "RGBA")

    # Fabric-specific texture lines.
    if fabric in ("Silk", "Chiffon", "Organza"):
        for y in range(0, height, 8):
            draw.line((0, y, width, y), fill=(255, 255, 255, 18), width=1)
    elif fabric in ("Denim", "Linen", "Khaddar"):
        for x in range(0, width, 7):
            draw.line((x, 0, x, height), fill=(50, 40, 30, 16), width=1)
        for y in range(0, height, 7):
            draw.line((0, y, width, y), fill=(255, 255, 255, 14), width=1)
    else:
        for y in range(0, height, 5):
            draw.line((0, y, width, y), fill=(255, 255, 255, 10), width=1)

    # A simple garment panel preview.
    draw.rounded_rectangle((120, 35, 780, 565), radius=38,
                           outline=(255, 255, 255, 110), width=3)
    draw.arc((260, 15, 640, 190), 0, 180, fill=(255, 255, 255, 150), width=4)
    draw.text((145, 48), placement, fill=(255, 255, 255, 190))

    if design:
        art = design.copy().convert("RGBA")
        art.thumbnail((470, 350), Image.Resampling.LANCZOS)
        x = (width - art.width) // 2
        y = 180 if placement.lower() in ("front", "shirt front", "chest") else 210
        # Thread preview with slight raised shadow.
        shadow = Image.new("RGBA", art.size, (0, 0, 0, 0))
        shadow.putalpha(art.getchannel("A").filter(ImageFilter.GaussianBlur(5)))
        bg_rgba = bg.convert("RGBA")
        bg_rgba.alpha_composite(shadow, (x + 3, y + 4))
        bg_rgba.alpha_composite(art, (x, y))
        bg = bg_rgba.convert("RGB")
    return bg


def groq_design_advice(prompt, fabric):
    api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
    if not api_key or requests is None:
        return ("Add a Groq API key in Streamlit Secrets to enable AI suggestions. "
                "Suggested starting point: use satin stitch for bold outlines, "
                "chain stitch for decorative lines, and French knots for small flower centres.")
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [
                    {"role": "system", "content": "You are an embroidery design assistant. Give practical, concise design guidance. Do not claim to create machine-ready DST/PES files."},
                    {"role": "user", "content": f"Fabric: {fabric}. Design request: {prompt}. Suggest motif layout, thread colours, and suitable stitch types."}
                ],
                "temperature": 0.6,
                "max_tokens": 450
            },
            timeout=30
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        return f"AI request could not be completed: {exc}"


def make_pdf(project_name, fabric, fabric_color, thread_color, placement, advice, design):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    page_w, page_h = A4

    pdf.setFillColorRGB(0.08, 0.25, 0.20)
    pdf.rect(0, page_h - 82, page_w, 82, fill=1, stroke=0)
    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(42, page_h - 45, "MINI EMBROIDERY STUDIO")
    pdf.setFont("Helvetica", 9)
    pdf.drawString(42, page_h - 62, "Design concept and tailor instruction sheet")

    y = page_h - 120
    pdf.setFillColorRGB(0.12, 0.12, 0.12)
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(42, y, project_name[:65])
    y -= 28

    details = [
        ("Fabric", fabric),
        ("Fabric colour", fabric_color),
        ("Thread colour", thread_color),
        ("Placement", placement),
        ("Prepared", datetime.now().strftime("%d %B %Y, %I:%M %p")),
    ]
    pdf.setFont("Helvetica", 10)
    for label, value in details:
        pdf.setFont("Helvetica-Bold", 10)
        pdf.drawString(48, y, f"{label}:")
        pdf.setFont("Helvetica", 10)
        pdf.drawString(145, y, str(value)[:75])
        y -= 19

    y -= 8
    if design:
        preview = design.convert("RGBA")
        preview.thumbnail((430, 270), Image.Resampling.LANCZOS)
        png = io.BytesIO()
        preview.save(png, format="PNG")
        png.seek(0)
        pdf.drawImage(ImageReader(png), 55, y - preview.height - 8,
                      width=preview.width, height=preview.height, mask="auto")
        y -= preview.height + 30

    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(42, y, "AI / design notes")
    y -= 17
    pdf.setFont("Helvetica", 9)
    for line in textwrap.wrap(advice or "No additional notes.", width=95):
        if y < 65:
            pdf.showPage()
            y = page_h - 55
            pdf.setFont("Helvetica", 9)
        pdf.drawString(48, y, line)
        y -= 13

    if y < 90:
        pdf.showPage()
        y = page_h - 55
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(42, y - 10, "Technical note")
    pdf.setFont("Helvetica", 8)
    pdf.drawString(42, y - 24, "This document is a visual concept sheet, not a machine-ready DST/PES/EXP stitch file.")
    pdf.save()
    buffer.seek(0)
    return buffer.getvalue()


if "design" not in st.session_state:
    st.session_state.design = None
if "advice" not in st.session_state:
    st.session_state.advice = ""

st.markdown("""
<style>
.stApp {background: #fbf8f1;}
h1, h2, h3 {color: #174638;}
div.stButton > button, div.stDownloadButton > button {
    background: #174638; color: white; border-radius: 9px; border: 0;
}
</style>
""", unsafe_allow_html=True)

st.title("🧵 Mini Embroidery Digitizing Studio")
st.caption("Design, preview and prepare embroidery concepts — all in one simple workspace.")
st.info("This MVP creates embroidery-style previews and instruction sheets. It does not yet generate machine-ready DST/PES/EXP stitch files.")

with st.sidebar:
    st.header("Project settings")
    project_name = st.text_input("Project name", "My Embroidery Design")
    fabric = st.selectbox("Select fabric", FABRICS)
    fabric_color = st.color_picker("Fabric colour", FABRIC_COLORS[fabric])
    thread_color = st.color_picker("Thread colour", "#b8860b")
    placement = st.selectbox("Design placement", ["Front", "Neckline", "Sleeves", "Cuffs", "Dupatta border", "Trouser hem", "Shirt front"])
    thickness = st.slider("Thread / outline thickness", 1, 9, 4)

tab_draw, tab_upload, tab_ai, tab_preview, tab_export = st.tabs([
    "✏️ Draw design", "📤 Upload & convert", "✨ AI assistant", "🪡 Fabric preview", "📄 Export PDF"
])

with tab_draw:
    st.subheader("Draw your own embroidery pattern")
    if st_canvas is None:
        st.error("Drawing canvas dependency is unavailable. Install the packages from requirements.txt and restart.")
    else:
        c1, c2 = st.columns([1, 2])
        with c1:
            drawing_color = st.color_picker("Pen colour", thread_color, key="drawing_color")
            brush = st.slider("Brush size", 1, 30, 5)
            tool = st.selectbox("Drawing tool", ["freedraw", "line", "rect", "circle", "transform"])
            st.caption("Use your mouse or touchscreen to draw in the canvas.")
        with c2:
            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 0.0)",
                stroke_width=brush,
                stroke_color=drawing_color,
                background_color="#fffdf8",
                height=420,
                width=700,
                drawing_mode=tool,
                key="embroidery_canvas",
                display_toolbar=True
            )
        if st.button("Use drawing as my design"):
            drawn = canvas_image(canvas_result)
            if drawn:
                st.session_state.design = remove_white_background(drawn)
                st.success("Your drawing has been added to the project.")
            else:
                st.warning("Draw something on the canvas first.")

with tab_upload:
    st.subheader("Upload an existing pattern")
    uploaded = st.file_uploader("Choose a PNG or JPG image", type=["png", "jpg", "jpeg"])
    if uploaded:
        original = Image.open(uploaded).convert("RGBA")
        st.image(original, caption="Uploaded design", use_container_width=True)
        if st.button("Convert to embroidery-style artwork"):
            cleaned = remove_white_background(original)
            st.session_state.design = embroidery_effect(cleaned, thread_color, thickness)
            st.success("Embroidery-style preview created.")
    st.caption("Tip: a clear image with a plain background usually gives a better result.")

with tab_ai:
    st.subheader("AI embroidery design assistant")
    prompt = st.text_area(
        "Describe the design you want",
        "A delicate floral neckline with leaves and small flowers in golden and green thread",
        height=110
    )
    if st.button("Ask AI for design guidance"):
        with st.spinner("Preparing embroidery suggestions..."):
            st.session_state.advice = groq_design_advice(prompt, fabric)
    if st.session_state.advice:
        st.markdown(st.session_state.advice)
    st.caption("The AI assistant provides design and stitch suggestions. It does not automatically create a machine stitch file.")

with tab_preview:
    st.subheader("Preview on selected fabric")
    if st.session_state.design is None:
        st.warning("First draw a design or upload an image.")
    else:
        styled = embroidery_effect(st.session_state.design, thread_color, thickness)
        preview = fabric_preview(styled, fabric, fabric_color, thread_color, placement)
        st.image(preview, caption=f"{fabric} fabric • {placement}", use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.image(styled, caption="Embroidery-style artwork", use_container_width=True)
        with col_b:
            st.write("**Selected settings**")
            st.write(f"- Fabric: {fabric}")
            st.write(f"- Thread: {thread_color}")
            st.write(f"- Placement: {placement}")
            st.write(f"- Outline thickness: {thickness}")

with tab_export:
    st.subheader("Download design documentation")
    if st.session_state.design is None:
        st.warning("Create or upload a design before exporting.")
    else:
        final_art = embroidery_effect(st.session_state.design, thread_color, thickness)
        st.image(final_art, caption="Artwork to be included in the PDF", width=350)
        notes = st.session_state.advice or "Add AI design guidance from the AI assistant tab, or provide stitch instructions to your embroiderer."
        pdf_bytes = make_pdf(project_name, fabric, fabric_color, thread_color, placement, notes, final_art)
        st.download_button(
            "Download A4 PDF design sheet",
            data=pdf_bytes,
            file_name="embroidery_design_sheet.pdf",
            mime="application/pdf"
        )

st.divider()
st.caption("Mini Embroidery Digitizing Studio • Hackathon MVP")
