import os
import cv2
import math
import numpy as np
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier


# Keep test_fixed.py, keras_model.h5, and labels.txt in the same folder.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "keras_model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "labels.txt")

OFFSET = 20
IMG_SIZE = 300

# Keep this order identical to the order used when training the model.
LABELS = [
    "Hello",
    "I love you",
    "No",
    "Okay",
    "Please",
    "Thank you",
    "Yes",
]


def main():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not os.path.isfile(LABELS_PATH):
        raise FileNotFoundError(f"Labels file not found: {LABELS_PATH}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not open the webcam. Check camera permissions or whether "
            "another application is using it."
        )

    detector = HandDetector(maxHands=1)
    classifier = Classifier(MODEL_PATH, LABELS_PATH)

    try:
        while True:
            success, img = cap.read()
            if not success or img is None:
                print("Could not read a frame from the webcam.")
                break

            imgOutput = img.copy()
            hands, img = detector.findHands(img)

            if hands:
                hand = hands[0]
                x, y, w, h = hand["bbox"]

                # Clamp the hand crop to the image boundaries.
                img_h, img_w = img.shape[:2]
                x1 = max(0, x - OFFSET)
                y1 = max(0, y - OFFSET)
                x2 = min(img_w, x + w + OFFSET)
                y2 = min(img_h, y + h + OFFSET)
                imgCrop = img[y1:y2, x1:x2]

                if imgCrop.size > 0:
                    imgWhite = np.ones(
                        (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8
                    ) * 255

                    crop_h, crop_w = imgCrop.shape[:2]
                    aspectRatio = crop_h / crop_w

                    if aspectRatio > 1:
                        k = IMG_SIZE / crop_h
                        wCal = max(1, math.ceil(k * crop_w))
                        imgResize = cv2.resize(imgCrop, (wCal, IMG_SIZE))
                        wGap = (IMG_SIZE - wCal) // 2
                        imgWhite[:, wGap:wGap + wCal] = imgResize
                    else:
                        k = IMG_SIZE / crop_w
                        hCal = max(1, math.ceil(k * crop_h))
                        imgResize = cv2.resize(imgCrop, (IMG_SIZE, hCal))
                        hGap = (IMG_SIZE - hCal) // 2
                        imgWhite[hGap:hGap + hCal, :] = imgResize

                    prediction, index = classifier.getPrediction(
                        imgWhite, draw=False
                    )

                    if 0 <= index < len(LABELS):
                        display_label = LABELS[index]
                        text_color = (0, 0, 0)
                    else:
                        display_label = "Unknown gesture"
                        text_color = (0, 0, 255)

                    cv2.putText(
                        imgOutput,
                        display_label,
                        (max(10, x1), max(40, y1 - 20)),
                        cv2.FONT_HERSHEY_COMPLEX,
                        1,
                        text_color,
                        2,
                    )
                    cv2.rectangle(
                        imgOutput, (x1, y1), (x2, y2), (0, 255, 0), 3
                    )

                    cv2.imshow("ImageCrop", imgCrop)
                    cv2.imshow("ImageWhite", imgWhite)

            cv2.imshow("Sign Language Detection", imgOutput)

            # Press q to close the webcam windows and stop the program.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
