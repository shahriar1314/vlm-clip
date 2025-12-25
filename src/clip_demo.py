import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

def main():
    device = "cpu"
    model_id = "openai/clip-vit-base-patch32"

    model = CLIPModel.from_pretrained(model_id).to(device)
    processor = CLIPProcessor.from_pretrained(model_id)

    image = Image.open("test.jpg").convert("RGB")

    texts = [
        "a photo of a cat",
        "a photo of a dog",
        "a photo of a car",
        "a photo of a person",
    ]

    inputs = processor(
        text=texts,
        images=image,
        return_tensors="pt",
        padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits_per_image[0]
        probs = logits.softmax(dim=0)

    for t, p in sorted(zip(texts, probs.tolist()), key=lambda x: x[1], reverse=True):
        print(f"{p:.4f}  {t}")

if __name__ == "__main__":
    main()
