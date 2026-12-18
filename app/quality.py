import cv2

def check_face_size(face):
    x1, y1, x2, y2 = face.bbox     #face bounding box coordinates

    width = x2 - x1
    height = y2 - y1

    if width < 80 or height < 80:   #threshold for minimum face size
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

    if blur_score < 50:   #threshold for maximum blur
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

    if brightness < 40:
        return False

    if brightness > 220:
        return False

    return True


def check_quality(frame, face):
    return (
        check_face_size(face)
        and check_blur(frame, face)
        and check_brightness(frame, face)
    )