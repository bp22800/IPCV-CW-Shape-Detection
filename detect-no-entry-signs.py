import numpy as np
import cv2
import os
import sys
import argparse


# Detect and draw boxes around no-entry signs in the given image
def detectAndDisplay(image):
	# Prepare image by turning it into greyscale and normalising lighting
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image_gray = cv2.equalizeHist(image_gray)

    # Perform Viola-Jones object detection
    signs = model.detectMultiScale(image_gray, scaleFactor=1.05, minNeighbors=3, flags=0, minSize=(10,10), maxSize=(300,300))

    # Draw boxes around signs found
    for i in range(0, len(signs)):
        start_point = (signs[i][0], signs[i][1])
        end_point = (signs[i][0] + signs[i][2], signs[i][1] + signs[i][3])
        colour = (0, 255, 0)
        thickness = 2
        image = cv2.rectangle(image, start_point, end_point, colour, thickness)
    
    return signs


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
def getDetectionsAndGroundTruth(ground_truth_filename, img_dir, output_dir, img_ext):
    ground_truth = readGroundTruth(ground_truth_filename)
    detections = {}
    
    # For each image in ground truth, detect signs, draw boxes onto image, and store them
    for img_name, box_info in ground_truth.items():
        # Read image
        image = cv2.imread(img_dir + "/" + img_name + img_ext, 1)

        # Get detections and draw detected (green) bounding boxes onto image
        detection = detectAndDisplay(image)
        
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


# Get intersection over union (IoU) of two boxes given by their start and end points
def getIOU(truth_start_point, truth_end_point, detection_start_point, detection_end_point):
    truth_dx = truth_end_point[0] - truth_start_point[0]
    truth_dy = truth_end_point[1] - truth_start_point[1]
    truth_area = truth_dx * truth_dy

    detection_dx = detection_end_point[0] - detection_start_point[0]
    detection_dy = detection_end_point[1] - detection_start_point[1]
    detection_area = detection_dx * detection_dy

    intersection_dx = min(truth_end_point[0], detection_end_point[0]) - max(truth_start_point[0], detection_start_point[0])
    intersection_dy = min(truth_end_point[1], detection_end_point[1]) - max(truth_start_point[1], detection_start_point[1])

    # no intersection so return IoU of 0
    if (intersection_dx <= 0) or (intersection_dy <= 0):
        return 0

    intersection = intersection_dx * intersection_dy
    union = truth_area + detection_area - intersection

    iou = intersection / union

    return iou

# Print out all detections that were successfull, i.e. detections where detected regions adequately overlap ground truth regions (IoU > 0.5)
# Also calculate and print true postive rates (TPR) and F1 scores
def getSuccessfulDetectionsUsingIOU(ground_truth_filename, img_dir, output_dir, img_ext):
    image_detections, ground_truth = getDetectionsAndGroundTruth(ground_truth_filename, img_dir, output_dir, img_ext)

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

# # Parse arguments
# parser = argparse.ArgumentParser(description='no-entry sign detection')
# parser.add_argument('-name', '-n', type=str, default='No_entry/NoEntry0.bmp')
# args = parser.parse_args()

# image_name = args.name
cascade_name = "NoEntryCascade/cascade.xml"

# Load the strong classifier
model = cv2.CascadeClassifier()
if not model.load(cascade_name):
    print('(!) Error loading cascade model')
    sys.exit(1)

getSuccessfulDetectionsUsingIOU('groundtruth.txt', 'No_entry', 'detections', '.bmp')




# ==== HOUGH ==============================================


