import torch
import torchvision.transforms as transforms

from PIL import Image, ImageOps

from model import EMNISTCNN

# Device
device = torch.device("cpu")

# EMNIST Balanced Classes
CLASSES = [
    '0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z',
    'a','b','d','e','f','g','h','n','q','r','t'
]

# Load Model
model = EMNISTCNN(num_classes=47)

model.load_state_dict(
    torch.load(
        "best_emnist_model.pth",
        map_location=device
    )
)

model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def predict_character(image):

    image = image.convert("L")

    # NO inversion
    # NO rotation
    # NO flip

    image = transform(image)

    image = image.unsqueeze(0)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        confidence, pred = torch.max(
            probabilities,
            dim=1
        )

        top3_prob, top3_idx = torch.topk(
            probabilities,
            3
        )

    predicted_character = CLASSES[pred.item()]

    top_predictions = []

    for i in range(3):

        idx = top3_idx[0][i].item()

        char = CLASSES[idx]

        conf = round(
            top3_prob[0][i].item() * 100,
            2
        )

        top_predictions.append((char, conf))

    return (
        predicted_character,
        confidence.item() * 100,
        top_predictions
    )

    # Convert to grayscale
    image = image.convert("L")

    # Invert colors
    image = ImageOps.invert(image)

    # EMNIST orientation correction
    image = image.rotate(-90, expand=True)
    image = image.transpose(Image.FLIP_LEFT_RIGHT)

    # Transform
    image = transform(image)

    image = image.unsqueeze(0)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        confidence, pred = torch.max(
            probabilities,
            dim=1
        )

        # Top 3 Predictions
        top3_prob, top3_idx = torch.topk(
            probabilities,
            3
        )

    predicted_character = CLASSES[pred.item()]

    top_predictions = []

    for i in range(3):

        idx = top3_idx[0][i].item()

        char = CLASSES[idx]

        conf = round(
            top3_prob[0][i].item() * 100,
            2
        )

        top_predictions.append(
            (char, conf)
        )

    return (
        predicted_character,
        confidence.item() * 100,
        top_predictions
    )