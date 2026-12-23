import cv2
from detection import OfficeDetection

detector = OfficeDetection()

image = cv2.imread("test.jpg")

if image is None:
    print("Please put an image named test.jpg in the project folder.")
else:
    output, results = detector.detect(image)

    cv2.imwrite("outputs/detected_image.jpg", output)

    print("\nDetection Results:")
    print(results)

    print("\nSaved: outputs/detected_image.jpg")
