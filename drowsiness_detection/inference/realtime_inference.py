import torch
import cv2
from torchvision import transforms


def realtime_inference(model, device= "cuda"):
    model.eval()
    cap = cv2.VideoCapture(0)

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        img = transform(frame).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(img).argmax(dim=1).item()

        label = ["Alert", "Drowsy", "Very Drowsy"][pred]
        cv2.putText(frame, label, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
