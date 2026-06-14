import cv2

# Create a blank image (for test)
img = cv2.imread("test.png")  # replace with an image path
if img is None:
    print("OpenCV is installed correctly! (no image found to display)")
else:
    cv2.imshow("Test", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
