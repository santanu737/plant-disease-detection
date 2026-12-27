import streamlit as st, torch, numpy as np
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

@st.cache_resource
def load():
    ck = torch.load("plant_model.pth", map_location="cpu")
    m = models.mobilenet_v2()
    m.classifier[1] = torch.nn.Linear(m.last_channel, len(ck["classes"]))
    m.load_state_dict(ck["model"])
    return m.eval(), ck["classes"]

model, classes = load()
st.title("Plant Disease Detector")
file = st.file_uploader("Upload a leaf photo", type=["jpg","jpeg","png"])

if file:
    img = Image.open(file).convert("RGB").resize((224,224))
    x = transforms.Compose([transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])(img).unsqueeze(0)
    with torch.no_grad():
        probs = model(x).softmax(1)[0]
    conf, idx = probs.max(0)

    cam = GradCAM(model=model, target_layers=[model.features[-1]])
    heat = cam(input_tensor=x, targets=None)[0]
    overlay = show_cam_on_image(np.array(img)/255.0, heat, use_rgb=True)

    st.image([img, overlay], caption=["Your photo", "Where the model looked"])
    st.subheader(classes[idx].replace("___", " - ").replace("_", " "))
    st.write(f"Confidence: {conf.item():.1%}")
    if conf < 0.6:
        st.warning("Not sure. Try a clearer photo of a single leaf.")