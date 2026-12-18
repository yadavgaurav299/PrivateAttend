import cv2

try:
    from .config import CAMERA_ID
except ImportError:
    from config import CAMERA_ID


def open_camera():
    cap = cv2.VideoCapture(CAMERA_ID)

    if not cap.isOpened():
        print(f"Could not open camera {CAMERA_ID}.")
        cap.release()
        return None

    return cap


def start_camera():
    cap = open_camera()

    if cap is None:
        return

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Could not read frame.")
            break

        cv2.imshow("Camera", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_camera()