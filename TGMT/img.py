import cv2 as cv
import easyocr
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

def crop_plate(img, x,y,w,h, pad=10):
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])
    return img[y1:y2, x1:x2]

def preprocess_plate(plate_img):
    h,w = plate_img.shape[:2]
    scale = 60.0 / h if h < 60 else 1.0
    resize = cv.resize(plate_img, None, fx=scale,fy= scale, interpolation=cv.INTER_CUBIC)
    gray = cv.cvtColor(resize, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    denoised = cv.fastNlMeansDenoising(binary, h=10)
    return denoised

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect license plates in an image.")
    parser.add_argument("image_path", help="Path to the input image file.")
    args = parser.parse_args()

    img_path = args.image_path
    
    # load image 
    img = cv.imread(img_path, cv.IMREAD_COLOR)
    if img is None:
        print(f"Error: Could not load image '{img_path}'")
        exit(1)
        
    # convert to gray 
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) #0 - 255

    #chuyển sang ảnh nhị phân để dễ dàng phát hiện các cạnh
    _, binary = cv.threshold(gray, 90, 255, cv.THRESH_BINARY) #0 - 1 
    # khử nhiễu
    denoise = cv.GaussianBlur(binary, (5, 5), 0) # chọn kỹ thuật khác

    #detect các cạnh có trong ảnh
    edges = cv.Canny(denoise, 20, 200)

    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(closed.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    candidate_plates = []
    img_size = img.shape[0] * img.shape[1] 

    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)
        aspect_ratio = w / h
        area_ratio = (w * h)/ img_size
        if (2.0 < aspect_ratio < 6.0) and (0.005 < area_ratio < 0.15):
            candidate_plates.append((x, y, w, h))
            cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    print(f"Found {len(candidate_plates)} candidate plate regions")

    for (x, y, w, h) in candidate_plates:
        plate_img = crop_plate(img, x, y, w, h)
        reader = easyocr.Reader(['en'], gpu=False) 
        plate_ready = preprocess_plate(plate_img)
        
        # Try multiple preprocessing approaches
        results = []
        
        # Original preprocessing
        result1 = reader.readtext(plate_ready, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
        results.extend(result1)
        
        # Try with inverted image
        inverted = cv.bitwise_not(plate_ready)
        result2 = reader.readtext(inverted, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
        results.extend(result2)
        
        # Try with sharpened image
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv.filter2D(plate_ready, -1, kernel)
        result3 = reader.readtext(sharpened, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
        results.extend(result3)
        
        # Filter and combine results
        valid_results = [(text, conf) for (bbox, text, conf) in results if conf > 0.3 and len(text.strip()) > 0]
        
        if valid_results:
            # Choose the result with highest confidence
            best_text, best_conf = max(valid_results, key=lambda x: x[1])
            print(f"Detected Text: {best_text}, Confidence: {best_conf:.2f}")
            
            # Draw the text on the original image
            cv.putText(img, best_text, (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        else:
            print("No text recognized in this plate region")

    # Display the result
    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    plt.figure(figsize=(12, 8))
    plt.imshow(img_rgb)
    plt.title("License Plate Detection")
    plt.axis('off')
    plt.tight_layout()
    
    # Save the result image
    output_path = img_path.rsplit('.', 1)[0] + '_detected.jpg'
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"Result saved to: {output_path}")
    
    plt.show()

