import torch
import sys

sys.path.append('DAN')  # your cloned repo

from networks.dan import DAN

model = DAN(num_class=7, num_head=4, pretrained=False)

state_dict = torch.load("dan_finetuned.pth", map_location='cpu')
model.load_state_dict(state_dict)

model.eval()
from PIL import Image
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

emotion_map = {
    0: "Surprise",
    1: "Fear",
    2: "Disgust",
    3: "Happy",
    4: "Sad",
    5: "Angry",
    6: "Neutral"
}


def predict_emotion(img_path):
    image = Image.open(img_path).convert('RGB')
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        logits = output[0]
        pred = torch.argmax(logits, dim=1).item()

    return emotion_map[pred]