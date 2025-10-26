import cv2
import numpy as np
import os

# Load the input image
image_path = "C:\\Users\\Emir\\Downloads\\SoconyGasolineSignboard.jpg"
orig_image = cv2.imread(image_path)  # Orijinal görüntüyü sakla
image = cv2.resize(orig_image.copy(), (320, 320))  # Çalışma için yeniden boyutlandır
annotated_image = image.copy()

# Store polygons
polygons = []
current_polygon = []
mask_saved = False

# Mouse callback function
def draw_polygon(event, x, y, flags, param):
    global current_polygon, annotated_image
    if event == cv2.EVENT_LBUTTONDOWN:
        current_polygon.append((x, y))
        if len(current_polygon) > 1:
            cv2.line(annotated_image, current_polygon[-2], current_polygon[-1], (0, 255, 0), 1)
        cv2.circle(annotated_image, (x, y), 3, (0, 0, 255), -1)

cv2.namedWindow("Annotation")
cv2.setMouseCallback("Annotation", draw_polygon)

while True:
    cv2.imshow("Annotation", annotated_image)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('c') and len(current_polygon) > 2:
        cv2.line(annotated_image, current_polygon[-1], current_polygon[0], (0, 255, 0), 1)
        polygons.append(np.array(current_polygon, np.int32))
        current_polygon = []

    elif key == ord('n'):
        if current_polygon:
            polygons.append(np.array(current_polygon, np.int32))
        current_polygon = []

    elif key == ord('i'):
        if current_polygon:
            polygons.append(np.array(current_polygon, np.int32))
        
        # Maskeyi oluştur (320x320 boyutunda)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for poly in polygons:
            cv2.fillPoly(mask, [poly], 255)
        
        # Maskeyi orijinal boyuta yeniden boyutlandır
        mask_resized = cv2.resize(mask, (orig_image.shape[1], orig_image.shape[0]))
        
        # Orijinal görüntüyü kullanarak inpainting yap
        inpainted_image = cv2.inpaint(orig_image, mask_resized, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        
        # Sonucu göster (orijinal boyutta)
        cv2.imshow("Inpainted", inpainted_image)
        cv2.waitKey(0)

    elif key == ord('s'):
        if polygons:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for poly in polygons:
                cv2.fillPoly(mask, [poly], 255)
            
            # Maskeyi orijinal boyuta yeniden boyutlandır
            mask_resized = cv2.resize(mask, (orig_image.shape[1], orig_image.shape[0]))
            
            # Orijinal görüntüyü kullanarak inpainting yap
            inpainted_image = cv2.inpaint(orig_image, mask_resized, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            
            # Kaydet
            base_name = os.path.splitext(image_path)[0]
            mask_path = base_name + "_mask.png"
            inpainted_path = base_name + "_inpainted.png"
            
            # Maskeyi ve sonucu orijinal boyutta kaydet
            cv2.imwrite(mask_path, mask_resized)
            cv2.imwrite(inpainted_path, inpainted_image)
            print(f"Saved mask as {mask_path}")
            print(f"Saved inpainted image as {inpainted_path}")
            mask_saved = True

    elif key == ord('q'):
        break

cv2.destroyAllWindows()