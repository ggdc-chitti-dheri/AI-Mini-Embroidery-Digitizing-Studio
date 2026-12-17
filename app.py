import os
import re
import requests
import streamlit as st

st.set_page_config(page_title="AI Embroidery Studio", page_icon="🧵", layout="wide")
st.title("🧵 AI Mini Embroidery Digitizing Studio")
st.write("Create continuous embroidery borders with Groq AI: long horizontal borders or four-sided rectangular frames.")

MODEL = "openai/gpt-oss-120b"
API_URL = "https://api.groq.com/openai/v1/chat/completions"


def get_api_key():
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.getenv("GROQ_API_KEY", "")


def extract_svg(response_text):
    match = re.search(r"<svg\b[\s\S]*?</svg>", response_text, re.IGNORECASE)
    if not match:
        raise ValueError(
            "Groq did not return SVG artwork. Try a shorter prompt or generate again."
        )
    svg = match.group(0)
    if re.search(
        r"<\s*(script|foreignObject|iframe|object|embed)\b|\bon\w+\s*=",
        svg,
        re.IGNORECASE,
    ):
        raise ValueError("Unsafe SVG content was rejected. Please generate again.")
    svg = re.sub(
        r'\s(?:href|xlink:href)\s*=\s*["\'](?:https?:|//|data:)[^"\']*["\']',
        "",
        svg,
        flags=re.IGNORECASE,
    )
    return svg


def call_groq(messages):
    key = get_api_key()
    if not key:
        raise ValueError(
            "GROQ_API_KEY is missing. Open Streamlit → Manage app → Settings → Secrets."
        )

    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": messages,
            "temperature": 0.65,
            "max_completion_tokens": 7000,
            "stream": False,
        },
        timeout=120,
    )

    if not response.ok:
        try:
            detail = response.json()
        except Exception:
            detail = response.text[:1000]
        raise RuntimeError(f"Groq API error {response.status_code}: {detail}")

    return response.json()["choices"][0]["message"]["content"]


def layout_instructions(border_layout):
    if border_layout == "Horizontal full-length border":
        return """
CANVAS AND LAYOUT — HORIZONTAL BORDER:
- Create a wide horizontal canvas: width 1600, height 500.
- Use SVG width="1600" height="500" viewBox="0 0 1600 500".
- The embroidery must form ONE continuous horizontal border.
- The pattern must travel from the extreme left edge to the extreme right edge.
- Fill the full usable width; do not create a small centered bouquet.
- Repeat the requested flowers/motifs at regular intervals across the entire width.
- Connect the repeats with continuous stems, vines, leaves, or decorative linking elements.
- Keep the border visually balanced from left to right.
- Keep most of the design within a horizontal band, leaving modest clear space above and below.
- Do not draw a four-sided frame.
"""
    return """
CANVAS AND LAYOUT — FOUR-SIDED RECTANGULAR BORDER:
- Create a square canvas: width 1000, height 1000.
- Use SVG width="1000" height="1000" viewBox="0 0 1000 1000".
- Create ONE complete rectangular embroidery frame around all FOUR sides.
- The border must run continuously along the top, right, bottom and left edges.
- Join the four sides neatly at all four corners; no missing corners or broken edges.
- Repeat the requested flowers/motifs evenly along the top and bottom.
- Repeat coordinated motifs along the left and right sides, rotated or arranged naturally.
- Keep the center mostly open and clear for fabric, garment or text placement.
- The frame must be visibly rectangular and balanced, not a central bouquet or circular wreath.
- Do not create only a horizontal border.
"""


SYSTEM = """
You are a professional embroidery pattern illustrator specializing in Pakistani clothing,
floral embroidery, neckline motifs, dupatta borders and garment trims.

Return ONLY one complete, valid SVG document. Do not use Markdown fences or explanations.

The user's selected border layout is mandatory. Follow the layout instructions exactly.
Draw the requested flowers and decorative elements as actual SVG vector shapes using paths,
circles, ellipses and lines. Do not use external images or image placeholders.

EMBROIDERY APPEARANCE:
- Make flowers recognizable, with layered petals and clear centers.
- For roses, use layered curved petals or spiral-like petal forms, not simple five-point flowers.
- Use leaves with visible central veins.
- Use connected stems and decorative vines where suitable.
- Simulate thread using layered strokes, short stitch marks, satin-stitch-like bands,
  French-knot dots and fine outlines.
- Use the exact requested main colours; add supporting colours only when appropriate.
- Make the pattern detailed, clean, attractive and suitable for fabric decoration.
- Distribute motifs evenly when the user asks for a border.
- Avoid large empty gaps in the border itself.
- Keep all drawing elements inside the SVG canvas.
- No watermark, labels, scripts, foreignObject, external links or embedded external images.
"""


def generate_border(prompt, fabric, fabric_colour, placement, border_layout, density):
    layout_rules = layout_instructions(border_layout)
    user_message = f"""
Create the embroidery artwork described below.

USER'S DESIGN REQUEST:
{prompt}

FABRIC: {fabric}
FABRIC COLOUR: {fabric_colour}
GARMENT PLACEMENT: {placement}
BORDER LAYOUT: {border_layout}
MOTIF DENSITY: {density}

{layout_rules}

IMPORTANT QUALITY CHECK BEFORE RETURNING:
1. Does the artwork match the requested flowers, colours and details?
2. Does it fill the complete selected border path?
3. For a horizontal border, does it run left-to-right across the whole canvas?
4. For a four-sided border, are all four sides and all four corners decorated and connected?
5. Is the center kept mostly open for the four-sided frame?
6. Is the SVG valid and complete?

Return only the SVG document.
"""
    answer = call_groq(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message},
        ]
    )
    return extract_svg(answer)


with st.sidebar:
    st.header("Fabric and placement")
    fabric = st.selectbox(
        "Fabric",
        ["Cotton", "Silk", "Velvet", "Lawn", "Chiffon", "Linen", "Denim", "Khaddar", "Organza"],
    )
    fabric_colour = st.selectbox(
        "Fabric colour",
        ["Ivory", "White", "Black", "Navy blue", "Bottle green", "Maroon", "Pink", "Beige"],
    )
    placement = st.selectbox(
        "Placement",
        ["Dupatta border", "Shirt hem", "Sleeves", "Cuffs", "Shirt front", "Trouser hem", "Bed linen"],
    )

st.subheader("✨ AI Border Designer")
st.write("Choose the border shape for each design. You can create either type whenever you need it.")

border_layout = st.radio(
    "Select border layout",
    ["Horizontal full-length border", "Four-sided rectangular border"],
    horizontal=False,
    help="Choose horizontal for a long trim, or four-sided for a complete rectangular frame.",
)

density = st.select_slider(
    "Embroidery density",
    options=["Light and delicate", "Balanced", "Dense and richly decorated"],
    value="Balanced",
)

default_prompt = (
    "A continuous border of beautiful pink roses, small pink rosebuds, "
    "dark green leaves and delicate golden connecting vines. Use detailed "
    "thread-like satin stitches and tiny French knots. Keep the roses evenly "
    "spaced and connected with leafy stems."
)

prompt = st.text_area(
    "Describe exactly what you want AI to draw",
    value=default_prompt,
    height=140,
    placeholder="Example: Full border of pink roses, green leaves and golden vines...",
)

if "generated_svg" not in st.session_state:
    st.session_state.generated_svg = ""
if "generated_layout" not in st.session_state:
    st.session_state.generated_layout = ""
if "generated_prompt" not in st.session_state:
    st.session_state.generated_prompt = ""

if st.button("🌸 Generate embroidery border", type="primary", use_container_width=True):
    if not prompt.strip():
        st.warning("Please enter a design description.")
    else:
        with st.spinner("Groq AI is creating your embroidery border. This may take a little time..."):
            try:
                svg = generate_border(
                    prompt.strip(),
                    fabric,
                    fabric_colour,
                    placement,
                    border_layout,
                    density,
                )
                st.session_state.generated_svg = svg
                st.session_state.generated_layout = border_layout
                st.session_state.generated_prompt = prompt.strip()
                st.success("Your embroidery border has been generated.")
            except Exception as error:
                st.error(str(error))

if st.session_state.generated_svg:
    st.divider()
    st.subheader("Your generated embroidery design")
    st.caption(
        f"Layout: {st.session_state.generated_layout} · "
        f"Fabric: {fabric} · Colour: {fabric_colour} · Placement: {placement}"
    )
    # SVG is displayed as vector artwork; it can be enlarged without pixelation.
    st.components.v1.html(
        f"""
        <div style="background:#fffdf8;padding:14px;border:1px solid #e5ddcf;border-radius:12px;overflow:auto;text-align:center">
            <div style="min-width:320px">{st.session_state.generated_svg}</div>
        </div>
        """,
        height=650,
        scrolling=True,
    )
    st.download_button(
        "⬇️ Download embroidery artwork (SVG)",
        data=st.session_state.generated_svg.encode("utf-8"),
        file_name="embroidery_border.svg",
        mime="image/svg+xml",
        use_container_width=True,
    )
    st.info(
        "This is AI-generated vector embroidery artwork for visual design and planning. "
        "It is not a machine-ready DST/PES/EXP stitch file."
    )

st.divider()
st.caption(
    "Powered by Groq. API availability, model access and free-tier rate limits are controlled by Groq."
    )
