import os, re, io, base64, json, sys
import numpy as np
from PIL import Image
import gradio as gr
from huggingface_hub import snapshot_download
from leffa.transform import LeffaTransform
from leffa.model import LeffaModel
from leffa.inference import LeffaInference
from leffa_utils.garment_agnostic_mask_predictor import AutoMasker
from leffa_utils.densepose_predictor import DensePosePredictor
from leffa_utils.utils import resize_and_center, get_agnostic_mask_hd
from preprocess.humanparsing.run_parsing import Parsing
from preprocess.openpose.run_openpose import OpenPose

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = [("black", "\u0623\u0633\u0648\u062f", "upper_body"),
          ("white-stripe", "\u0623\u0628\u064a\u0636 \u0628\u062e\u0637", "upper_body"),
          ("olive", "\u0632\u064a\u062a\u064a", "upper_body"),
          ("red", "\u0623\u062d\u0645\u0631", "upper_body"),
          ("hoodie", "\u0647\u0648\u062f\u064a \u0643\u062d\u0644\u064a", "upper_body"),
          ("denim-jacket-white", "\u062c\u0627\u0643\u064a\u062a \u062c\u064a\u0646\u0632", "upper_body"),
          ("red-dress-white", "\u0641\u0633\u062a\u0627\u0646 \u0623\u062d\u0645\u0631", "dresses")]

def crop_white(im):
    im = im.convert("RGBA")
    bb = im.split()[3].getbbox()
    if bb:
        im = im.crop(bb)
    pad = int(max(im.size) * 0.04)
    canvas = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (255, 255, 255, 255))
    canvas.paste(im, (pad, pad), im)
    return canvas.convert("RGB")

def load_garments():
    src = open(os.path.join(HERE, "camera.html"), encoding="utf-8").read()
    blk = src[src.find("window.NW_GARMENTS"):]
    raw = dict(re.findall(r'"([a-z-]+)":\s*"data:image/webp;base64,([A-Za-z0-9+/=]+)"', blk))
    out = []
    d = os.path.join(HERE, "garments")
    os.makedirs(d, exist_ok=True)
    for gid, label, gtype in LABELS:
        if gid not in raw:
            continue
        p = os.path.join(d, gid + ".png")
        crop_white(Image.open(io.BytesIO(base64.b64decode(raw[gid])))).save(p)
        out.append({"id": gid, "label": label, "type": gtype, "path": p})
    return out

CK = os.environ.get("LEFFA_CKPT", "./ckpts")
if not os.path.isdir(os.path.join(CK, "stable-diffusion-inpainting")):
    snapshot_download(repo_id="franciszzj/Leffa", local_dir=CK,
                      allow_patterns=["densepose/*", "schp/*", "humanparsing/*", "openpose/*",
                                      "stable-diffusion-inpainting/*", "virtual_tryon.pth"])

GARMENTS = load_garments()
print("garments:", [g["id"] for g in GARMENTS], flush=True)

mask_predictor = AutoMasker(densepose_path=CK + "/densepose", schp_path=CK + "/schp")
densepose_predictor = DensePosePredictor(config_path=CK + "/densepose/densepose_rcnn_R_50_FPN_s1x.yaml",
                                         weights_path=CK + "/densepose/model_final_162be9.pkl")
parsing = Parsing(atr_path=CK + "/humanparsing/parsing_atr.onnx", lip_path=CK + "/humanparsing/parsing_lip.onnx")
openpose = OpenPose(body_model_path=CK + "/openpose/body_pose_model.pth")
vt = LeffaModel(pretrained_model_name_or_path=CK + "/stable-diffusion-inpainting",
                pretrained_model=CK + "/virtual_tryon.pth", dtype="float16")
inf = LeffaInference(model=vt)
print("models ready", flush=True)

def try_on(person_path, garment_id):
    g = [x for x in GARMENTS if x["id"] == garment_id][0]
    src = Image.open(person_path)
    ref = Image.open(g["path"])
    src = resize_and_center(src, 768, 1024)
    ref = resize_and_center(ref, 768, 1024)
    arr = np.array(src)
    rgb = src.convert("RGB")
    mp, _ = parsing(rgb.resize((384, 512)))
    kp = openpose(rgb.resize((384, 512)))
    mask = get_agnostic_mask_hd(mp, kp, g["type"]).resize((768, 1024))
    seg = densepose_predictor.predict_seg(arr)[:, :, ::-1]
    data = LeffaTransform()({"src_image": [src], "ref_image": [ref], "mask": [mask],
                             "densepose": [Image.fromarray(seg)]})
    out = inf(data, ref_acceleration=False, num_inference_steps=30, guidance_scale=2.5, seed=42, repaint=False)
    return out["generated_image"][0]

with gr.Blocks(title="NILE WEAR") as demo:
    gr.Markdown("## NILE WEAR\n\u0627\u0631\u0641\u0639 \u0635\u0648\u0631\u0629\u060c \u0627\u062e\u062a\u0627\u0631 \u0627\u0644\u0642\u0645\u064a\u0635\u060c \u0648\u0627\u0636\u063a\u0637 \u0627\u0644\u0628\u0633\u0647\u0627")
    with gr.Row():
        person = gr.Image(type="filepath", label="\u0635\u0648\u0631\u062a\u0643")
        out = gr.Image(label="\u0627\u0644\u0646\u062a\u064a\u062c\u0629")
    pick = gr.Radio(choices=[(g["label"], g["id"]) for g in GARMENTS], value=GARMENTS[0]["id"], label="\u0627\u062e\u062a\u0627\u0631 \u0627\u0644\u0642\u0645\u064a\u0635")
    go = gr.Button("\u0627\u0644\u0628\u0633\u0647\u0627", variant="primary")
    go.click(try_on, inputs=[person, pick], outputs=out)

demo.queue().launch(share=True)
