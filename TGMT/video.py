import cv2 as cv
import easyocr
import argparse
import os

def crop_plate(img, x, y, w, h, pad=10):
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])
    return img[y1:y2, x1:x2]

def preprocess_plate(plate_img):
    h, w = plate_img.shape[:2]
    scale = 60.0 / h if h < 60 else 1.0
    resize = cv.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    gray = cv.cvtColor(resize, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    denoised = cv.fastNlMeansDenoising(binary, h=10)
    return denoised

def detect_plates_in_frame(img):
    """Detect license plates in a single frame"""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 90, 255, cv.THRESH_BINARY)
    denoise = cv.GaussianBlur(binary, (5, 5), 0)
    edges = cv.Canny(denoise, 20, 200)
    
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)
    
    contours, _ = cv.findContours(closed.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    plates = []
    img_size = img.shape[0] * img.shape[1]
    
    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)
        aspect_ratio = w / h if h > 0 else 0
        area_ratio = (w * h) / img_size if img_size > 0 else 0
        
        if (2.0 < aspect_ratio < 6.0) and (0.005 < area_ratio < 0.15):
            plates.append((x, y, w, h))
            cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    return img, plates

def recognize_text_in_plates(img, plates):
    """Recognize text in detected license plates"""
    reader = easyocr.Reader(['en'], gpu=False)
    results = []
    
    for (x, y, w, h) in plates:
        plate_img = crop_plate(img, x, y, w, h)
        plate_ready = preprocess_plate(plate_img)
        
        # Try multiple approaches
        candidates = []
        
        result1 = reader.readtext(plate_ready, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
        candidates.extend([(text, conf) for (bbox, text, conf) in result1 if conf > 0.3])
        
        inverted = cv.bitwise_not(plate_ready)
        result2 = reader.readtext(inverted, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
        candidates.extend([(text, conf) for (bbox, text, conf) in result2 if conf > 0.3])
        
        if candidates:
            best_text, best_conf = max(candidates, key=lambda x: x[1])
            results.append((best_text, best_conf, x, y))
            cv.putText(img, best_text, (x, y - 10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    
    return img, results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect license plates in a video.")
    parser.add_argument("video_path", help="Path to the input video file.")
    parser.add_argument("--output", help="Path to save output video (optional).")
    args = parser.parse_args()
    
    video_path = args.video_path
    
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found.")
        exit(1)
    
    # Open video
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{video_path}'")
        exit(1)
    
    # Get video properties
    fps = cap.get(cv.CAP_PROP_FPS)
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    
    print(f"Video info: {width}x{height} @ {fps} FPS, {total_frames} frames")
    
    # Setup video writer if output path specified
    if args.output:
        fourcc = cv.VideoWriter_fourcc(*'mp4v')
        out = cv.VideoWriter(args.output, fourcc, fps, (width, height))
    else:
        out = None
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detect plates
        frame, plates = detect_plates_in_frame(frame)
        
        # Recognize text
        if plates:
            frame, results = recognize_text_in_plates(frame, plates)
            for text, conf, x, y in results:
                print(f"Frame {frame_count}: Detected '{text}' (confidence: {conf:.2f})")
        
        # Write frame
        if out:
            out.write(frame)
        
        # Display progress
        if frame_count % 30 == 0:
            print(f"Processing... {frame_count}/{total_frames} frames")
    
    cap.release()
    if out:
        out.release()
        print(f"Output video saved to: {args.output}")
    
    print(f"Video processing complete! {frame_count} frames processed.")
