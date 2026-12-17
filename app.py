import os, re, io, base64, requests
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="AI Embroidery Studio", page_icon="🧵", layout="wide")
st.title("🧵 AI Mini Embroidery Digitizing Studio")
st.caption("Use Groq AI to create embroidery vector artwork from a description or your own sketch.")

MODEL = "openai/gpt-oss-120b"
API_URL = "https://api.groq.com/openai/v1/chat/completions"

def api_key():
    try:
        value = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        value = ""
    return value or os.getenv("GROQ_API_KEY", "")

def get_svg(text):
    match = re.search(r"<svg\b[\s\S]*?</svg>", text, re.I)
    if not match:
        raise ValueError("AI did not return SVG artwork. Please try again with a simpler prompt.")
    svg = match.group(0)
    if re.search(r"<\s*(script|foreignObject|iframe|object|embed)\b|\bon\w+\s*=", svg, re.I):
        raise ValueError("Unsafe SVG content was rejected. Please generate again.")
    svg = re.sub(r'\s(?:href|xlink:href)\s*=\s*["\'](?:https?:|//|data:)[^"\']*["\']', "", svg, flags=re.I)
    return svg

def groq(messages):
    key = api_key()
    if not key:
        raise ValueError("GROQ_API_KEY is missing. Add it in Streamlit → Manage app → Settings → Secrets.")
    response = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": MODEL, "messages": messages, "temperature": 0.7, "max_completion_tokens": 6000},
        timeout=120
    )
    if not response.ok:
        try: detail = response.json()
        except Exception: detail = response.text[:800]
        raise RuntimeError(f"Groq API error {response.status_code}: {detail}")
    return response.json()["choices"][0]["message"]["content"]

SYSTEM = """You are an expert embroidery illustrator. Return ONLY one complete SVG document, no markdown.
Use width='800' height='800' viewBox='0 0 800 800'. Create an original, visually complete embroidery motif.
Use SVG paths, circles, ellipses and lines. Make thread texture visible with layered strokes, stitch marks,
satin-stitch-like bands and French-knot dots. Use tasteful colours and balanced composition.
Keep everything inside the canvas. No scripts, external images, links, text labels, watermarks or foreignObject."""

def make_text_design(prompt, fabric, colour, placement):
    brief = f"Draw this embroidery: {prompt}. Fabric: {fabric}, colour: {colour}, placement: {placement}. Center the motif."
    return get_svg(groq([{"role":"system","content":SYSTEM},{"role":"user","content":brief}]))

def make_sketch_design(prompt, data_url, fabric, colour, placement):
    content = [
        {"type":"text","text":f"Transform this sketch into polished thread embroidery. Preserve its main layout. {prompt}. Fabric {fabric}, colour {colour}, placement {placement}. Return only SVG."},
        {"type":"image_url","image_url":{"url":data_url}}
    ]
    return get_svg(groq([{"role":"system","content":SYSTEM},{"role":"user","content":content}]))

with st.sidebar:
    fabric = st.selectbox("Fabric", ["Cotton","Silk","Velvet","Lawn","Chiffon","Linen","Denim","Khaddar","Organza"])
    colour = st.selectbox("Fabric colour", ["Ivory","White","Black","Navy blue","Bottle green","Maroon","Pink","Beige"])
    placement = st.selectbox("Placement", ["Neckline","Sleeves","Cuffs","Dupatta border","Shirt front","Trouser hem"])

if "svg" not in st.session_state: st.session_state.svg = ""
if "brief" not in st.session_state: st.session_state.brief = ""

t1, t2, t3 = st.tabs(["✨ Text to embroidery","✏️ Sketch to embroidery","📥 Preview & download"])

with t1:
    st.subheader("Describe the design you want AI to draw")
    prompt = st.text_area("Design prompt", "Pakistani bridal neckline with golden vines, pink roses, green leaves and traditional floral motifs.", height=120)
    if st.button("Generate embroidery artwork", type="primary"):
        with st.spinner("Groq AI is drawing your embroidery vector artwork..."):
            try:
                st.session_state.svg = make_text_design(prompt, fabric, colour, placement)
                st.session_state.brief = prompt
                st.success("Artwork generated. Open Preview & download.")
            except Exception as e: st.error(str(e))

with t2:
    st.subheader("Draw a rough sketch for AI to refine")
    st.write("Draw a flower, leaf, border or neckline using your mouse or touchscreen.")
    pen = st.color_picker("Pen colour", "#b8862b")
    width = st.slider("Pen thickness", 1, 18, 5)
    sketch = st_canvas(fill_color="rgba(255,255,255,0)", stroke_width=width, stroke_color=pen,
                       background_color="#FFFFFF", height=360, width=520,
                       drawing_mode="freedraw", key="embroidery_sketch")
    instructions = st.text_area("How should AI improve your sketch?",
        "Preserve my layout and turn it into elegant golden thread embroidery with floral details.")
    if st.button("Transform my sketch into embroidery", type="primary"):
        if sketch.image_data is None:
            st.warning("Draw something first.")
        else:
            im = Image.fromarray(sketch.image_data.astype("uint8")).convert("RGB")
            im.thumbnail((700,700))
            buf = io.BytesIO(); im.save(buf, format="PNG")
            data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            with st.spinner("Groq vision model is studying your sketch and drawing the SVG..."):
                try:
                    st.session_state.svg = make_sketch_design(instructions, data_url, fabric, colour, placement)
                    st.session_state.brief = instructions
                    st.success("Sketch transformed. Open Preview & download.")
                except Exception as e: st.error(str(e))

with t3:
    st.subheader("Your embroidery artwork")
    if st.session_state.svg:
        st.components.v1.html(
            f"<div style='background:#fffdf8;padding:16px;border:1px solid #ddd;border-radius:12px'>{st.session_state.svg}</div>",
            height=650, scrolling=True)
        st.download_button("Download SVG artwork", st.session_state.svg.encode(), "embroidery_design.svg", "image/svg+xml")
        st.caption(f"{fabric} · {colour} · {placement}")
        st.info("This is AI-generated vector embroidery artwork, not a machine-ready DST/PES stitch file.")
    else: st.info("Generate artwork in either of the first two tabs.")

st.divider()
st.caption("Groq free-tier availability and rate limits depend on your account and current model access.")
