"""Offline signature verification - one-page demo (Gradio).
Run:  python signature_app.py   (Windows: double-click run_app.bat)  ->  the browser opens by itself.
Needs next to it: model.pt, bank.npz, config.json, sigcore.py, demo_samples/"""
import os, glob, time, random
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import numpy as np
import gradio as gr
from PIL import Image
from sigcore import preprocess, to_gray
import zoo as zoomod

HERE = os.path.dirname(os.path.abspath(__file__))
FOUND = zoomod.discover(HERE)
if not FOUND: raise SystemExit("No models found. Put the folders you got from the team (models/<id>/) next to this file.")
ORDER = sorted(FOUND, key=lambda k: (FOUND[k]["info"].get("member", FOUND[k]["card"].get("member", 9)), k))
_LOADED = {}
def get_model(mid):
    if mid not in _LOADED:
        f = FOUND[mid]; _LOADED[mid] = zoomod.Zoo(f["folder"], f["card"])
    return _LOADED[mid]
def label(mid):
    f = FOUND[mid]; i, c = f["info"], f["cv"]
    m = i.get("member", f["card"].get("member", "?")); t = i.get("title", mid)
    e = f" - {c['cv_eer']:.1f}%" if "cv_eer" in c else ""
    return (f"Member {m} | {t}{e}", mid)
MODEL_CHOICES = [label(m) for m in ORDER]
DEFAULT_MODEL = "m2_pretrained_resnet18_ft_svm_hardneg_v2" if "m2_pretrained_resnet18_ft_svm_hardneg_v2" in FOUND else ORDER[0]
DEMO_DIR = os.path.join(HERE, "demo_samples")
MIN_REFS = 3
WRITERS = sorted(os.path.basename(d) for d in glob.glob(os.path.join(DEMO_DIR, "w*")))
CHOICES = [(f"Demo writer {w[1:]}", w) for w in WRITERS]

def model_card(mid):
    f = FOUND[mid]; i, c = f["info"], f["cv"]
    m = i.get("member", f["card"].get("member", "?"))
    h = f"**{i.get('title', mid)}** &nbsp;(Member {m}, {f['card'].get('family','')})\n\n"
    if "cv_eer" in c:
        h += f"11-fold study: **EER {c['cv_eer']:.1f} % ± {c['cv_eer_std']:.1f}**  ·  accept threshold {c['threshold']:+.3f}\n\n"
    return h + i.get("how", "")

def _files(w, kind): return sorted(glob.glob(os.path.join(DEMO_DIR, w, f"{kind}_*.png")))
def _ink(p): return float((np.asarray(p) < 128).mean())

def _box(color, text, sub=""):
    return (f"<div style='padding:18px 20px;border-radius:12px;background:{color};color:white;font-size:26px;font-weight:700;text-align:center'>{text}</div>"
            f"<div style='margin-top:8px;text-align:center;font-size:15px;opacity:.85'>{sub}</div>")

def _verdict(score, thr, ms, note=""):
    thr = float(thr)
    ok = score >= thr
    sub = f"score {score:+.2f} (accept from {thr:+.2f}) &nbsp;·&nbsp; {ms:.0f} ms {note}"
    return _box("#1b7f3b", "✔ GENUINE", sub) if ok else _box("#b3261e", "✘ FORGED", sub)

# ---------------------------------------------------------------- step 1: choose the person
def _wait(): return _box("#555", "waiting for a signature…")
def pick_demo(w, mid):
    if not w: return None, [], "No demo_samples folder found.", _wait()
    imgs = [np.array(Image.open(p).convert("L")) for p in _files(w, "ref")]
    prof = get_model(mid).enroll(imgs)
    return prof, imgs, f"✅ **{CHOICES[WRITERS.index(w)][0]}** is ready ({len(imgs)} references, enrolled in {prof.enroll_s:.1f} s). Now show a signature on the right.", _wait()

def change_model(mid, w, files, cam):
    """New model: card + threshold slider + re-enrol the same person."""
    T = round(float(FOUND[mid]["card"]["threshold"]), 3)
    sl = gr.update(minimum=round(T - 1.5, 3), maximum=round(T + 1.5, 3), value=T)
    if files and len(files) >= MIN_REFS: out = enrol_own(files, cam, mid)
    else: out = pick_demo(w, mid)
    return (model_card(mid), sl) + tuple(out)

def enrol_own(files, cam, mid):
    files = files or []
    if len(files) < MIN_REFS:
        return None, [], f"Upload at least {MIN_REFS} pictures of your real signature (12 is best). Now: {len(files)}.", _box("#555", "waiting for a signature…")
    imgs = [preprocess(to_gray(f if isinstance(f, str) else f.name, camera=cam)) for f in files]
    prof = get_model(mid).enroll(imgs)
    return prof, imgs, f"✅ **Your signature** is ready ({len(imgs)} references). Now show a signature on the right.", _box("#555", "waiting for a signature…")

# ---------------------------------------------------------------- step 2: check a signature
def _check(img, prof, thr, mid, camera=False, note="", processed=False):
    if prof is None: return _box("#555", "Choose a person first (left)"), None
    g = to_gray(img, camera=camera)
    if g is None: return _box("#555", "waiting for a signature…"), None
    p = g if processed else preprocess(g)          # demo images are already preprocessed: doing it twice ruins them
    if _ink(p) < 0.003: return _box("#a15c00", "No signature found in this picture"), p
    t0 = time.perf_counter(); s = float(get_model(mid).score(prof, [p])[0]); ms = (time.perf_counter() - t0) * 1000
    return _verdict(s, thr, ms, note), p

def check_image(img, prof, thr, cam, mid): return _check(img, prof, thr, mid, cam)
def check_sketch(sk, prof, thr, mid):       return _check(sk, prof, thr, mid)

def try_example(kind, w, prof, thr, mid):
    if prof is None or not _files(w, kind): return None, _box("#555", "Choose a person first (left)"), None
    path = random.choice(_files(w, kind)); arr = np.array(Image.open(path).convert("L"))
    v, p = _check(arr, prof, thr, mid, note=f"&nbsp;·&nbsp; <i>(this example was {'genuine' if kind == 'gen' else 'a skilled forgery'})</i>", processed=True)
    return arr, v, p

# ---------------------------------------------------------------- live camera
def live(frame, prof, thr, hist, mid):
    hist = list(hist or [])
    if prof is None: return _box("#555", "Choose a person first"), None, "", hist
    if frame is None: return _box("#555", "waiting for the camera…"), None, "", hist
    t0 = time.perf_counter(); p = preprocess(to_gray(frame, camera=True))
    if _ink(p) < 0.003: return _box("#a15c00", "Show a signature on white paper"), p, "", hist
    s = float(get_model(mid).score(prof, [p])[0]); ms = (time.perf_counter() - t0) * 1000
    hist = (hist + [(s, ms)])[-15:]; ss, mm = np.mean([h[0] for h in hist]), np.mean([h[1] for h in hist])
    return _verdict(ss, thr, mm, "(average of the last frames)"), p, f"~{1000 / mm:.1f} decisions per second", hist

ABOUT = """
**Limits:** every model was trained and tested on CEDAR scans only. Phone photos and drawings are a different kind of image, so expect worse results there; use the built-in examples for a reliable demo. Accuracy was measured with 12 reference signatures. The number next to each model is its equal error rate over an 11-fold, writer-disjoint study (±5 points of fold-to-fold noise). Research demo, not a security product.
"""

with gr.Blocks(title="Signature Verification", theme=gr.themes.Soft()) as demo:
    prof, hist = gr.State(None), gr.State([])
    gr.Markdown("# ✍️ Signature Verification\nPick a model and a person, show a signature, and the answer appears by itself.")
    mdd = gr.Dropdown(MODEL_CHOICES, value=DEFAULT_MODEL, label="Model (each team member picks their own)", interactive=True)
    mcard = gr.Markdown(model_card(DEFAULT_MODEL))
    with gr.Row(equal_height=False):
        with gr.Column(scale=4):
            gr.Markdown("### ① Whose signature?")
            dd = gr.Dropdown(CHOICES, value=WRITERS[0] if WRITERS else None, label="Demo writer", interactive=True)
            who = gr.Markdown()
            gal = gr.Gallery(label="Reference signatures", columns=6, height=140, show_label=True)
            with gr.Accordion("…or use my own signatures", open=False):
                files = gr.File(label="Drop 3–12 pictures of your real signature here", file_count="multiple", file_types=["image"])
                cam_own = gr.Checkbox(label="they are phone photos", value=False)
        with gr.Column(scale=6):
            gr.Markdown("### ② Show a signature to check")
            img = gr.Image(label="Drop / paste / take a picture", sources=["upload", "webcam", "clipboard"], type="numpy", height=230)
            cam_chk = gr.Checkbox(label="this is a phone / camera photo", value=False)
            with gr.Row():
                b_gen = gr.Button("🎲 Try a genuine example"); b_forg = gr.Button("🎲 Try a forged example")
            verdict = gr.HTML(_box("#555", "waiting for a signature…"))
            prev = gr.Image(label="what the model sees", height=120, show_label=True)
            with gr.Accordion("✏️ Draw it instead", open=False):
                sk = gr.Sketchpad(type="numpy", canvas_size=(600, 200), brush=gr.Brush(default_size=3, colors=["#000000"], color_mode="fixed"), label="click the brush icon, then draw")
                b_sk = gr.Button("Check my drawing", variant="primary")
            with gr.Accordion("🎥 Live camera (real-time)", open=False):
                webcam = gr.Image(sources=["webcam"], streaming=True, type="numpy", height=240, label="hold a signature on white paper in front of the camera")
                lv = gr.HTML(); lp = gr.Image(label="what the model sees", height=110); ls = gr.Markdown()
            with gr.Accordion("⚙️ Advanced & about", open=False):
                T0 = round(float(FOUND[DEFAULT_MODEL]["card"]["threshold"]), 3)
                thr = gr.Slider(round(T0 - 1.5, 3), round(T0 + 1.5, 3), value=T0, step=0.01, label="Strictness (accept signatures scoring above this; higher = stricter)")
                gr.Markdown(ABOUT)

    # events: everything updates automatically
    outs_who = [prof, gal, who, verdict]
    dd.change(pick_demo, [dd, mdd], outs_who)
    mdd.change(change_model, [mdd, dd, files, cam_own], [mcard, thr] + outs_who)
    demo.load(change_model, [mdd, dd, files, cam_own], [mcard, thr] + outs_who)
    files.change(enrol_own, [files, cam_own, mdd], outs_who)
    img.input(check_image, [img, prof, thr, cam_chk, mdd], [verdict, prev])
    b_gen.click(lambda w, p, t, m: try_example("gen", w, p, t, m), [dd, prof, thr, mdd], [img, verdict, prev])
    b_forg.click(lambda w, p, t, m: try_example("forg", w, p, t, m), [dd, prof, thr, mdd], [img, verdict, prev])
    b_sk.click(check_sketch, [sk, prof, thr, mdd], [verdict, prev])
    webcam.stream(live, [webcam, prof, thr, hist, mdd], [lv, lp, ls, hist], stream_every=0.5, time_limit=300)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), inbrowser=True)
