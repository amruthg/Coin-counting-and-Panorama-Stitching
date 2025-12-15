import cv2
import numpy as np

def detect_and_compute_keypoints(image):
    sift = cv2.SIFT_create()
    return sift.detectAndCompute(image, None)

def match_keypoints(desc1, desc2):
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(desc1, desc2, k=2)
    return [m for m, n in matches if m.distance < 0.75 * n.distance]

def stitch_images(img1, img2):
    keypoints1, descriptors1 = detect_and_compute_keypoints(img1)
    keypoints2, descriptors2 = detect_and_compute_keypoints(img2)
    
    matches = match_keypoints(descriptors1, descriptors2)
    
    if len(matches) > 4:
        src_pts = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        height, width, _ = img2.shape
        panorama = cv2.warpPerspective(img1, H, (width * 2, height))
        panorama[0:height, 0:width] = img2
        
        return panorama
    else:
        print("Not enough matches found")
        return None

if __name__ == "__main__":
    img1 = cv2.imread("left.jpeg")
    img1 = cv2.resize(img1, (800, 600))
    img2 = cv2.imread("right.jpeg")
    img2 = cv2.resize(img2, (800, 600))
    
    panorama = stitch_images(img1, img2)
    
    if panorama is not None:
        cv2.imwrite("panorama.jpg", panorama)
        cv2.imshow("Panorama", panorama)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
