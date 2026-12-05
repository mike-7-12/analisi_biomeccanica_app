import streamlit as st
import utils as u
import numpy as np
import qrcode
from io import BytesIO
from datetime import datetime
from pillow_heif import register_heif_opener
from PIL import Image, ImageOps
import time
import streamlit.components.v1 as components

oggi = datetime.now().strftime("%Y-%m-%d") 

st.set_page_config(page_title='Mobility Analyzer', layout='centered', page_icon=":material/self_improvement:", initial_sidebar_state="collapsed")

if "Windows" in st.context.headers["User-Agent"]:
    mimes = ["image/*", "video/*", "heic", "heif", "mov"]
else:
    mimes = ["image/*", "video/*"]

with st.sidebar:
#     def get_internal_ip():
#         with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
#             try:
#                 s.connect(("8.8.8.8", 1))
#                 return s.getsockname()[0]
#             except Exception:
#                 return "127.0.0.1"

#     # Build the network URL (adjust port if you use a different one)
#     port = 8501  # default Streamlit port
#     internal_ip = get_internal_ip()
#     network_url = f"http://{internal_ip}:{port}"

#     st.write(f"Network URL: {network_url}")

    # Generate QR code
    qr = qrcode.make("https://mobility-analyzer.streamlit.app/")
    buf = BytesIO()
    qr.save(buf, format="PNG")
    buf.seek(0)
    st.image(buf, caption="Scan to open on your phone")

if 'home' not in st.session_state:
    st.session_state.home = True
if 'elaborate' not in st.session_state:
    st.session_state.elaborate = False
if 'run_id' not in st.session_state:
    st.session_state.run_id = 0

def run_elab():
    if st.session_state.acq is not None:
        st.session_state.home = False
        st.session_state.elaborate = True
        st.session_state.run_id += 1
        
    
def reset():
    st.session_state.home = True
    for k in list(st.session_state.keys()):
        if k != 'home':
            st.session_state[k] = False

if st.session_state.home:
    st.header("Benvenuto nell'app di analisi della mobilità", divider="green", text_alignment="center", icon=":material/self_improvement:")
    st.markdown("Per iniziare, carica una foto o un video e seleziona quali angoli articolari ti interessano", text_alignment="center")
    with st.container(border=False, horizontal_alignment="center"):
        with st.expander("Raccomandazioni", icon=":material/stream:"):
            st.write("Per una accuratezza maggiore nella rilevazione dei centri articolari e minor tempi di elaborazione, usa alcune accortezze nella registrazione dei video e foto:  \n" \
            "-Usa la fotocamera posteriore del telefono  \n"  \
            "-Tieni il telefono fermo, alla stessa altezza e distanza a ogni sessione.  \n" \
            "-Inquadra il corpo intero, con il movimento perpendicolare alla fotocamera.  \n" \
            "-Mantieni sempre lo stesso orientamento (verticale o orizzontale).  \n" \
            "-Usa luce uniforme e abiti che contrastino con lo sfondo.  \n" \
            "-**iPhone**: *Impostazioni > Fotocamera > Formati > Più compatibile*, video 1080p a 30 fps, no HDR.  \n" \
            "-**Android**: *1080p a 30 fps* e HEVC/HEIF disattivato, se disponibile.  \n" \
            "-Registra video **brevi di pochi secondi**.")

    with st.container(border=True, horizontal=True):
        col11, col12 = st.columns([1, 2], gap="large")
        with col11:
            if not st.toggle("Scatta una foto"):
                st.session_state['acq'] = st.file_uploader('Clicca per selezionare un file', type=mimes)#, "jpeg", "png", "heic", "heif", "mov"], accept_multiple_files=False)
            else:
                st.session_state['acq'] = st.camera_input("Inquadra e scatta", resolution="1080p")
        with col12:
            st.session_state['name'] = st.text_input("Inserisci il nome del soggetto", placeholder="Soggetto1")
            st.session_state['exc'] = st.text_input("Inserisci il nome dell'esercizio", placeholder="Esercizio1")

    with st.container(border=True, horizontal_alignment="center"):
        st.write("Seleziona gli angoli articolari da analizzare:")
        col21, col22 = st.columns(2, gap="xxsmall", wrap=False)
        with col21:
            st.write("**LATO SINISTRO**")
            l_elbow = st.toggle('Gomito', key=0)          
            l_hip = st.toggle('Anca', key=1)          
            l_knee = st.toggle('Ginocchio', key=2)
            l_shoul = st.toggle('Spalla', key=3)
        with col22:
            st.write("**LATO DESTRO**")
            r_elbow = st.toggle('Gomito', key=4)
            r_hip = st.toggle('Anca', key=5) 
            r_knee = st.toggle('Ginocchio', key=6)
            r_shoul = st.toggle('Spalla', key=7)

        st.session_state["ang_dict"] = {"gomito dx":r_elbow, "gomito sx":l_elbow, "anca dx":r_hip, "anca sx":l_hip, "ginocchio dx":r_knee, "ginocchio sx":l_knee, "spalla sx":l_shoul, "spalla dx":r_shoul}

    with st.container(horizontal_alignment="center"):
        st.session_state["model"] = st.segmented_control("Modello:", ["lite", "full", "heavy"], selection_mode="single", required=True, help="Scegli lite per maggior velocità, full o heavy per maggior precisione", default="full")
    st.button("Avvia elaborazione", type="primary", icon=":material/hub:", width="stretch", on_click=run_elab)


if st.session_state.elaborate:

    components.html(
    f"""<!-- run {st.session_state.run_id} -->
    <script>
      const doc = window.parent.document;
      const main = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('section.main');
      if (main) main.scrollTo({{top: 0}});
    </script>""",
    height=0,
    )

    st.header("Visualizzazione risultati", divider="green", text_alignment="center")
    st.space()
    bar = st.empty()
    bar.progress(15, "Elaborazione avviata...")
    acq = st.session_state.acq
    name = st.session_state.name
    exc = st.session_state.exc
    ang_dict = st.session_state.ang_dict
    model = st.session_state.model
    time.sleep(0.8)
    bar.progress(35, "Elaborazione in corso...")

    if acq is None or model is None:
        st.toast("Carica un file valido")
        reset()    
    if acq.type[:5] == "image" or acq.type[:11]=="application":
        register_heif_opener()

        img = Image.open(acq)
        img = ImageOps.exif_transpose(img).convert("RGB")   # corregge la rotazione e uniforma i canali
        img_rgb = np.array(img)

        if img is None:
            st.error("Impossibile leggere l'immagine: formato non supportato o file corrotto.")
            reset()

        annotated, coords, a = u.run_img_acquisition(img_rgb, 1, ang_dict, name, exc, model)
        bar.progress(60, "Elaborazione in corso...")
        time.sleep(0.5)
        bar.progress(100, "Elaborazione conclusa")
        time.sleep(0.3)
        bar.empty()
        st.toast("Analisi degli angoli articolari completata!", icon=":material/target_check:")
        with st.container(border=True):
            st.image(annotated)
            st.write("Angolo di flessione di:")
            for j, ang in a.items():
                if ang:
                    st.metric(f"{j}", value=f"{ang}°", border=True, delta_color="primary")
        col31, col32 = st.columns(2)
        with col31:
            st.download_button("Salva l'immagine e gli angoli articolari", data=u.array_to_image_bytes(annotated), mime="image/png", file_name=f"{name}_{oggi}_{exc}.png", on_click="ignore", type="primary", icon=":material/download:", width="stretch")

    elif acq.type[:5] == "video":
        bar.progress(58, "Elaborazione in corso...")
        annotated, coords, amax, amin = u.run_video_acquisition(acq, 1, ang_dict, name, exc, model)
        bar.progress(80, "Ci siamo quasi...")
        time.sleep(0.4)
        bar.progress(100, "Elaborazione conclusa")
        time.sleep(0.4)
        bar.empty()
        st.toast("Analisi degli angoli articolari completata!", icon=":material/target_check:")
        with st.container(border=True):
            st.video(annotated, autoplay=True, loop=True)
            massimi, minimi = st.columns(2, gap="medium")
            with massimi:
                st.write("Angolo massimo di flessione di:")
            with minimi:
                st.write("Angolo minimo di flessione di:")
            for j, ang in amax.items():
                if ang:
                    with massimi:
                        st.metric(f"{j}", value=f"{ang}°", border=True)
                    with minimi:    
                        st.metric(f"{j}",  value=f"{amin[j]}°", border=True)
        col31, col32 = st.columns(2)
        with col31:
            st.download_button("Salva il video e gli angoli articolari", data=annotated, mime="video/mp4", file_name=f"{name}_{oggi}_{exc}.mp4", on_click="ignore", type="primary", icon=":material/download:", width="stretch")



    with col32:
        st.button("Analizza un nuovo esercizio", on_click=reset, icon=":material/repeat:", width="stretch")