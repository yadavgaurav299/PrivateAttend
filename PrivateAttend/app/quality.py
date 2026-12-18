import cv2

try:
    from .config import MIN_FACE_SIZE, MIN_BLUR_SCORE, MIN_BRIGHTNESS, MAX_BRIGHTNESS
except ImportError:
    from config import MIN_FACE_SIZE, MIN_BLUR_SCORE, MIN_BRIGHTNESS, MAX_BRIGHTNESS

def check_face_size(face):
    x1, y1, x2, y2 = face.bbox     #face bounding box coordinates

    width = x2 - x1
    height = y2 - y1

    if width < MIN_FACE_SIZE or height < MIN_FACE_SIZE:   #threshold for minimum face size
        return False

    return True

def check_blur(frame, face):
    x1, y1, x2, y2 = face.bbox

    height, width = frame.shape[:2]   #frame dimensions excluding channels

    x1 = max(0, x1)
    y1 = max(0, y1)

    x2 = min(width, x2)    #face coordinates never go outside the camera frame
    y2 = min(height, y2)

    face_image = frame[y1:y2, x1:x2]

    if face_image.size == 0:
        return False

    gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)    #we only ned brightness information, so we convert to grayscale

    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()   #Store the result using 64-bit floating-point values. this output image datatype

    if blur_score < MIN_BLUR_SCORE:   #threshold for maximum blur
        return False

    return True


def check_brightness(frame, face):
    x1, y1, x2, y2 = face.bbox
    
    height, width = frame.shape[:2]   #frame dimensions excluding channels
    
    x1 = max(0, x1)
    y1 = max(0, y1)
    
    x2 = min(width, x2)    #face coordinates never go outside the camera frame
    y2 = min(height, y2)
    
    face_image = frame[y1:y2, x1:x2]

    if face_image.size == 0:
        return False

    gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)

    brightness = gray.mean()    #Mean brightness of the face region

    if brightness < MIN_BRIGHTNESS:
        return False

    if brightness > MAX_BRIGHTNESS:
        return False

    return True


def check_quality(frame, face):
    return (
        check_face_size(face)
        and check_blur(frame, face)
        and check_brightness(frame, face)
    )


def quality_problem(frame, face):
    """Return a specific, human-readable reason if the face is unusable, else None."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return "Your face is cut off at the edge of the camera view."

    if (x2 - x1) < MIN_FACE_SIZE or (y2 - y1) < MIN_FACE_SIZE:
        return f"Move closer to the camera (face is {x2 - x1}px, needs {MIN_FACE_SIZE}px)."

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())

    if brightness < MIN_BRIGHTNESS:
        return f"Too dark (brightness {brightness:.0f}, needs {MIN_BRIGHTNESS}+). Add light in front of your face."

    if brightness > MAX_BRIGHTNESS:
        return f"Too bright (brightness {brightness:.0f}, max {MAX_BRIGHTNESS}). Avoid a light directly behind or on your face."

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if sharpness < MIN_BLUR_SCORE:
        return (f"Image too soft (sharpness {sharpness:.0f}, needs {MIN_BLUR_SCORE}+). "
                "Add light, wipe the camera lens and hold still.")

    return None
