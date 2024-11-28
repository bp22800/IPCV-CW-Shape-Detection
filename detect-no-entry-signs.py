import numpy as np
import cv2
import os
import sys
import argparse


# Converts image values into range 0-255
def normalise(image):
    fromZeroImage = image - image.min() # All values >= 0
    normalisedImage = (fromZeroImage / fromZeroImage.max()) * 255
    return normalisedImage


# Returns gradient image (showing edges) and also gradient directions for the given greyscale image
# Note: They are not normalised i.e. the values for both are not between 0 and 255
def sobel(image):
    # Define kernels
    dx = np.array([[-1, 0, 1], [-2,0,2], [-1,0,1]])
    dy = np.array([[-1,-2,-1], [ 0,0,0], [ 1,2,1]])

    # Do convolution
    df_dx = cv2.filter2D(image, -1, dx)
    df_dy = cv2.filter2D(image, -1, dy)

    # Calculate gradient magnitudes and directions for each pixel
    magnitude = np.sqrt(df_dx**2 + df_dy**2)
    direction = np.arctan(df_dy / (df_dx + 1e-10)) # Add small 1e-10 to prevent divide by zero error

    return magnitude, direction


# Finds circles in the given greyscale image
def hough(image, thresh_s, thresh_h, min_r=0, max_r=None, min_centre_dist=20, output_stages=False):
    width = image.shape[1]
    height = image.shape[0]

    magnitude, direction = sobel(image)

    mag_norm = normalise(magnitude)
    mag_thresh = (mag_norm > thresh_s) * 255

    if output_stages:
        cv2.imwrite('hough-stage.jpg', mag_thresh)
        input('Press key to continue...')

    max_x0 = width # Max x of cicle centre is edge of image
    max_y0 = height # Max y of circle centre is edge of image

    if max_r == None:
        max_r = round(min(width, height) / 2) # Set max radius to be half of whichever of width and height is smallest

    # Set up Hough space
    hough_space = np.zeros((max_x0, max_y0, max_r))

    ys, xs = mag_thresh.nonzero()
    angles = direction[ys,xs]
    rs = range(min_r, max_r)

    # For each radius, calculate all circle centres (x0, y0) for each (x, y) in image and cast votes in Hough space for these circles
    for r in rs:
        # Get the circle centres (x0, y0) using the image points (x, y), the radius r and angle for that (x, y)
        # Note: We repeat the following for both positive and negative so that we consider both directions along gradient (one way pointing out of circle and one way pointing in)
        # which we must do since there is no way to universally tell which way is towards circle centre based only on gradient direction (circle could be dark on light or light on dark)
        x0s = np.rint(np.concatenate([xs + r * np.cos(angles), xs - r * np.cos(angles)])).astype(int)
        y0s = np.rint(np.concatenate([ys + r * np.sin(angles), ys - r * np.sin(angles)])).astype(int)

        # Check which circle centres are within bounds of image
        x0s_in_image = np.logical_and((x0s > 0), (x0s < width))
        y0s_in_image = np.logical_and((y0s > 0), (y0s < height))
        valid_indices = np.logical_and(x0s_in_image, y0s_in_image).nonzero()

        # Get valid circle centres
        filtered_x0s = x0s[valid_indices]
        filtered_y0s = y0s[valid_indices]

        # Cast a vote in the Hough space for all valid circle centres with radius r
        np.add.at(hough_space, (filtered_x0s, filtered_y0s, r), 1)
    
    # Display the Hough space
    if output_stages:
        hough_space_2d = hough_space.sum(axis=2) # Collapse 3rd dimension by summing r's
        hough_space_2d = hough_space_2d.T # Change shape from (x, y) to (y, x) to orient image correctly
        cv2.imwrite('hough-stage.jpg', hough_space_2d)
        input('Press key to continue...')

    # Threshold the Hough space
    hough_thresh = hough_space > thresh_h

    # Display the thresholded Hough space
    if output_stages:
        hough_thresh_2d = hough_thresh.sum(axis=2)
        hough_thresh_2d = hough_thresh_2d.T
        cv2.imwrite('hough-stage.jpg', normalise(hough_thresh_2d))
        input('Press key to continue...')
    
    # Get parameters of all circles found in thresholded Hough space in form [x0, y0, r]
    circles = np.transpose(hough_thresh.nonzero()).tolist()

    # Do non maximum suppression to only get best circle from each cluster in thresholded Hough space
    found_circles = []
    while circles:
        # Get highest-voted circle
        highestVotes = 0
        highestVotedCircle = None
        for circle in circles:
            votes = hough_space[circle[0], circle[1], circle[2]]
            if votes > highestVotes:
                highestVotes = votes
                highestVotedCircle = circle
        
        # Add highest-voted circle to final list
        found_circles.append(highestVotedCircle)
        
        # Remove highest-voted circle from circles
        circles.remove(highestVotedCircle)

        x0 = highestVotedCircle[0]
        y0 = highestVotedCircle[1]

        circles_too_close = []

        # For all other circles, check if any are too close to highest-voted circle
        for other_circle in circles:
            other_x0 = other_circle[0]
            other_y0 = other_circle[1]
            dist = np.sqrt((x0 - other_x0)**2 + (y0 - other_y0)**2)

            # If other circle's centre is too close to highest-voted circle, then mark it for removal
            if dist < min_centre_dist:
                circles_too_close.append(other_circle)
        
        # Remove all other circles that are marked for removal
        for circle in circles_too_close:
            circles.remove(circle)
    
    # Show image with circles
    if output_stages:
        # Draw the found circles onto the original image
        for circle in found_circles:
            centre = (circle[0], circle[1])
            radius = circle[2]
            colour = (0, 0, 255) # colour in BGR format
            cv2.circle(image, centre, radius, colour, thickness=2)
        cv2.imwrite('hough-stage.jpg', image)
        input('Press key to continue...')

    return found_circles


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
	# Prepare image for Viola-Jones object detection by converting it into greyscale and normalising lighting
    grey_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grey_image = cv2.equalizeHist(grey_image)

    # Perform Viola-Jones object detection
    if do_hough or do_colour:
        # Looser object detector parameters for doing Viola-Jones detection alongside Hough circle detection or colour-based detection
        detections = model.detectMultiScale(grey_image, scaleFactor=1.01, minNeighbors=1, flags=0, minSize=(10,10), maxSize=(300,300))
    else:
        # Tighter object detector parameters for doing only Viola-Jones detection
        detections = model.detectMultiScale(grey_image, scaleFactor=1.01, minNeighbors=25, flags=0, minSize=(10,10), maxSize=(300,300))
    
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

        # Do opening morphological operation to remove noise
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
