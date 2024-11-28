import numpy as np
import cv2
import os
import sys
import argparse
from hough import hough


# TODO: Make Hough only accept grey-scale image and make it not draw circles onto image
# TODO: Look at Teams to check if convolution and Gaussian blur etc. functions should be implemented myself or if it is okay to use OpenCV functions


# Get intersection over union (IoU) of two boxes given by their start and end points
def getIOU(box_1_start_point, box_1_end_point, box_2_start_point, box_2_end_point):
    box_1_dx = box_1_end_point[0] - box_1_start_point[0]
    box_1_dy = box_1_end_point[1] - box_1_start_point[1]
    box_1_area = box_1_dx * box_1_dy

    box_2_dx = box_2_end_point[0] - box_2_start_point[0]
    box_2_dy = box_2_end_point[1] - box_2_start_point[1]
    box_2_area = box_2_dx * box_2_dy

    intersection_dx = min(box_1_end_point[0], box_2_end_point[0]) - max(box_1_start_point[0], box_2_start_point[0])
    intersection_dy = min(box_1_end_point[1], box_2_end_point[1]) - max(box_1_start_point[1], box_2_start_point[1])

    # no intersection so return IoU of 0
    if (intersection_dx <= 0) or (intersection_dy <= 0):
        return 0

    intersection = intersection_dx * intersection_dy
    union = box_1_area + box_2_area - intersection

    iou = intersection / union

    return iou


# Detect and draw boxes around no-entry signs in the given image
def detectAndDisplay(image, do_hough=False, do_colour=False):
	# Prepare image by turning it into greyscale and normalising lighting
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image_gray = cv2.equalizeHist(image_gray)


    # Perform Viola-Jones object detection
    if do_hough or do_colour:
        # Looser object detector parameters for doing Viola-Jones detection alongside Hough circle detection or colour-based detection
        detections = model.detectMultiScale(image_gray, scaleFactor=1.01, minNeighbors=1, flags=0, minSize=(10,10), maxSize=(300,300))
    else:
        # Tighter object detector parameters for doing only Viola-Jones detection
        detections = model.detectMultiScale(image_gray, scaleFactor=1.01, minNeighbors=25, flags=0, minSize=(10,10), maxSize=(300,300))
    
    # Perform Hough circle detection
    if do_hough or do_colour:
        filtered_detections = []

        # Convert image to greyscale
        grey_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        grey_image = grey_image.astype(np.float32)

        # Find circles in image
        if do_colour:
            found_circles = hough(grey_image, thresh_s=20, thresh_h=10, min_r=10, max_r=100, min_centre_dist=30, output_stages=False)
        else:
            found_circles = hough(grey_image, thresh_s=20, thresh_h=15, min_r=10, max_r=100, min_centre_dist=30, output_stages=False)

        # Get bounding boxes for detected circles
        circle_boxes = []
        for circle in found_circles:
            x0, y0, r = circle
            x = x0 - r
            y = y0 - r
            width = height = 2 * r
            box = [x, y, width, height]
            circle_boxes.append(box)

        # For each detection from the Viola-Jones object detector, check it against all circle bounding boxes and only keep the
        # detections that overlap with a circle region (since no-entry signs are circles so a valid detection should contain a circle)
        for detection in detections:
            detection_start_point = (detection[0], detection[1])
            detection_end_point = (detection[0] + detection[2], detection[1] + detection[3])

            for circle_box in circle_boxes:
                circle_box_start_point = (circle_box[0], circle_box[1])
                circle_box_end_point = (circle_box[0] + circle_box[2], circle_box[1] + circle_box[3])

                iou = getIOU(detection_start_point, detection_end_point, circle_box_start_point, circle_box_end_point)

                if iou > 0.4:
                    filtered_detections.append(detection)
                    break
        
        detections = filtered_detections
    
    # Perform colour-based detection
    if do_colour:
        filtered_detections = []

        image_HSV = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Note: In HSV colour format, the red hue range spans the lower and upper regions of the range,
        # hence why we do two thresholds below and then combine them

        # Threshold the image to identify red regions (below is thresholding lower part of hue range)
        # Note: Colour is in (H, S, V) format
        # Note: H range is 0-180, S range is 0-255, V range is 0-255
        colour_lower_bound = np.array([ 0, 150,  20], dtype='uint8')
        colour_upper_bound = np.array([10, 255, 255], dtype='uint8')
        thresh1 = cv2.inRange(image_HSV, colour_lower_bound, colour_upper_bound)

        # Threshold upper part of hue range
        colour_lower_bound = np.array([160, 150,  20], dtype='uint8')
        colour_upper_bound = np.array([180, 255, 255], dtype='uint8')
        thresh2 = cv2.inRange(image_HSV, colour_lower_bound, colour_upper_bound)

        # Combine thresholds into single one
        thresh = thresh1 + thresh2

        # Do opening morphological operation to remove background noise
        kernel = np.ones((5,5), dtype='uint8')
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        # Get contours
        thresh, contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        # cv2.drawContours(image, contours, -1, (0, 255, 0), 3) # FOR VISUALS

        # Get bounding boxes using contours
        colour_boxes = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            start_point = (x, y)
            end_point = (x + width, y + height)

            # colour = (255, 0, 0)
            # image = cv2.rectangle(image, start_point, end_point, colour, 3) FOR VISUALS

            colour_boxes.append([x, y, width, height])
        
        # For each detection from the Viola-Jones object detector, check it against all red colour bounding boxes and only keep the
        # detections that overlap with a red region (since no-entry signs are red so a valid detection should contain a red colour region)
        for detection in detections:
            detection_start_point = (detection[0], detection[1])
            detection_end_point = (detection[0] + detection[2], detection[1] + detection[3])

            num_intersections = 0

            for colour_box in colour_boxes:
                colour_box_start_point = (colour_box[0], colour_box[1])
                colour_box_end_point = (colour_box[0] + colour_box[2], colour_box[1] + colour_box[3])

                iou = getIOU(detection_start_point, detection_end_point, colour_box_start_point, colour_box_end_point)

                # If one big red region intersects significantly with detection box, then it is a valid detection
                if iou > 0.5:
                    filtered_detections.append(detection)
                    break
                
                # If we get two smaller red regions that intersect with detection box, then it is a valid detection
                elif iou > 0.1:
                    num_intersections += 1
                    if num_intersections == 2:
                        filtered_detections.append(detection)
                        break
        
        detections = filtered_detections

    # Draw boxes around signs found
    for i in range(0, len(detections)):
        start_point = (detections[i][0], detections[i][1])
        end_point = (detections[i][0] + detections[i][2], detections[i][1] + detections[i][3])
        colour = (0, 255, 0)
        thickness = 2
        image = cv2.rectangle(image, start_point, end_point, colour, thickness)
    
    return detections


# Read ground truths from file
def readGroundTruth(filename):
    ground_truth = {}

    # Read bounding boxes as ground truth
    with open(filename) as f:
        # Read each line in text file
        for line in f.readlines():
            if not line.isspace():
                content_list = line.split(",")
                img_name = content_list[0]
                x = float(content_list[1])
                y = float(content_list[2])
                width = float(content_list[3])
                height = float(content_list[4])

                # Store ground truth
                if img_name not in ground_truth:
                    ground_truth[img_name] = [(x, y, width, height)]
                else:
                    ground_truth[img_name].append((x, y, width, height))
    
    return ground_truth


# Read ground truths from file, draw bounding boxes over each image along with detected boxes,
# write images with boxes, and return ground truth and detections
def getDetectionsAndGroundTruth(ground_truth_filename, img_dir, output_dir, img_ext, do_hough=False, do_colour=False):
    ground_truth = readGroundTruth(ground_truth_filename)
    detections = {}
    
    # For each image in ground truth, detect signs, draw boxes onto image, and store them
    for img_name, box_info in ground_truth.items():
        # Read image
        image = cv2.imread(img_dir + "/" + img_name + img_ext, 1)

        # Get detections and draw detected (green) bounding boxes onto image
        detection = detectAndDisplay(image, do_hough, do_colour)
        
        # Store detection
        detections[img_name] = detection

        # Draw true (red) bounding boxes onto image
        for box in box_info:
            x = np.int32(box[0])
            y = np.int32(box[1])
            width = np.int32(box[2])
            height = np.int32(box[3])
            start_point = (x, y)
            end_point = (x + width, y + height)
            colour = (0, 0, 255)
            thickness = 2
            image = cv2.rectangle(image, start_point, end_point, colour, thickness)

        # Save image with bounding box
        cv2.imwrite(output_dir + "/" + "detected_" + img_name + img_ext, image)
    
    return detections, ground_truth


# Print out all detections that were successfull, i.e. detections where detected regions adequately overlap ground truth regions (IoU > 0.5)
# Also calculate and print true postive rates (TPR) and F1 scores
def getSuccessfulDetectionsUsingIOU(ground_truth_filename, img_dir, output_dir, img_ext, do_hough=False, do_colour=False):
    image_detections, ground_truth = getDetectionsAndGroundTruth(ground_truth_filename, img_dir, output_dir, img_ext, do_hough, do_colour)

    threshold = 0.5

    tpr_list = []
    f1_list = []

    for img_name in ground_truth:
        print('-----------')
        print('', img_name)
        print('-----------')
        print('-> Successful detections:')

        truths = ground_truth[img_name]
        detections = image_detections[img_name]

        num_truths = len(truths)

        # tally of true positives
        tp = 0

        # tally of false positives
        fp = 0

        for detection in detections:
            # Get start and end point for detection
            detection_start_point = (int(detection[0]), int(detection[1]))
            detection_end_point = (int(detection[0] + detection[2]), int(detection[1] + detection[3]))

            sign_correctly_detected = False
            matched_truth = None

            for truth in truths:
                # Get start and end point for truth box
                x = truth[0]
                y = truth[1]
                width = truth[2]
                height = truth[3]
                truth_start_point = (x, y)
                truth_end_point = (x + width, y + height)

                iou = getIOU(truth_start_point, truth_end_point, detection_start_point, detection_end_point)

                if iou > threshold:
                    # We have successful detection, so print info about intersection
                    print('   * At region with start point', detection_start_point, 'and end point', detection_end_point, 'with IoU score of', iou)
                    
                    sign_correctly_detected = True
                    matched_truth = truth
            
            if sign_correctly_detected:
                # Successful detection means a true positive
                tp += 1
                # Remove from the list the truth that matches with this detection,
                # so that any other detections that also have IoU > 0.5 with this truth
                # don't also get counted as a correct detection
                ground_truth[img_name].remove(matched_truth)
            else:
                # The detection doesn't match any true sign so it is a false positive
                fp += 1
        
        # Calculate and show TPR (true positive rate) a.k.a recall
        tpr = recall = tp / num_truths
        tpr_list.append(tpr)
        print('-> TPR:', tpr)

        # Calculate precision (check if tp + fp is 0 to prevent division by 0 error)
        if tp + fp == 0:
            precision = 0
        else:
            precision = tp / (tp + fp)

        # Calculate F1 score (check if precision + recall is 0 to prevent division by 0 error)
        if precision + recall == 0:
            f1 = 0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)

        f1_list.append(f1)

        # Show F1 score
        print('-> F1 score:', f1)
        print()
    
    mean_tpr = sum(tpr_list) / len(tpr_list)
    mean_f1 = sum(f1_list) / len(f1_list)

    print('Mean TPR:', mean_tpr)
    print('Mean F1 score:', mean_f1)


# ==== MAIN ==============================================

# Parse arguments
parser = argparse.ArgumentParser(description='no-entry sign detection')
parser.add_argument('-name', '-n', type=str, default='No_entry/NoEntry0.bmp', help='name of file to detect no-entry signs in')
parser.add_argument('-evaluate', action='store_true', help='use images and ground truths specified in \'groundtruth.txt\' file to evaluate the performance of the object detector')
parser.add_argument('-hough', action='store_true', help='use Hough circle detection to improve no-entry sign detection (can be used along with -name or -evaluate)')
parser.add_argument('-colour', action='store_true', help='use colour-based detection and Hough circle detection to improve no-entry sign detection (can be used along with -name or -evaluate)')
parser.set_defaults(evaluate=False)
parser.set_defaults(hough=False)
parser.set_defaults(colour=False)
args = parser.parse_args()

# image_name = args.name
cascade_name = "NoEntryCascade/cascade.xml"

# Load the strong classifier
model = cv2.CascadeClassifier()
if not model.load(cascade_name):
    print('(!) Error loading cascade model')
    sys.exit(1)

do_evaluation = args.evaluate
do_hough = args.hough
do_colour = args.colour

if (do_evaluation):
   # Evaluate the object detector
   getSuccessfulDetectionsUsingIOU('groundtruth.txt', 'No_entry', 'detections', '.bmp', do_hough, do_colour)
else:
    # Run object detector on given image
    img_name = args.name
    image = cv2.imread(img_name, 1)

    detectAndDisplay(image, do_hough, do_colour)

    cv2.imwrite('detected.jpg', image)
