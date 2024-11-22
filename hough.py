import cv2
import numpy as np


def convolution(image, kernel):
    kernelRadius = int(kernel.shape[0]/2)
    paddedImage = cv2.copyMakeBorder(image, kernelRadius, kernelRadius, kernelRadius, kernelRadius, cv2.BORDER_REPLICATE)
    output = np.zeros(image.shape)
    
    for y in range(0, image.shape[0]):
        for x in range(0, image.shape[1]):
            patch = paddedImage[y:y+kernel.shape[0], x:x+kernel.shape[1]]
            outputPixel = (patch * kernel).sum()
            output[y, x] = outputPixel
    
    return output


# Converts image values into range 0-255
def normalise(image):
    fromZeroImage = image - image.min() # All values >= 0
    normalisedImage = (fromZeroImage / fromZeroImage.max()) * 255
    return normalisedImage


# Returns gradient image (showing edges) and also gradient directions for the given image
# Note: They are not normalised i.e. the values for both are not between 0 and 255
def sobel(image):
    # Convert image to greyscale
    grey_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grey_image = grey_image.astype(np.float32)

    # Define kernels
    dx = np.array([[-1, 0, 1], [-2,0,2], [-1,0,1]])
    dy = np.array([[-1,-2,-1], [ 0,0,0], [ 1,2,1]])

    # Do convolution
    df_dx = convolution(grey_image, dx)
    df_dy = convolution(grey_image, dy)

    # Calculate gradient magnitudes and directions for each pixel
    magnitude = np.sqrt(df_dx**2 + df_dy**2)
    direction = np.arctan(df_dy / (df_dx + 1e-10)) # Add small 1e-10 to prevent divide by zero error

    return magnitude, direction


# Finds circles in the given image
def hough(image, thresh_s, thresh_h, min_r=0, max_r=None, min_centre_dist=20, output_stages=False):
    width = image.shape[1]
    height = image.shape[0]

    # image = cv2.GaussianBlur(image, (5,5), 5)
    # cv2.imwrite('hough-stage.jpg', image)
    # input('Press key to continue...')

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

    test_image = np.zeros(image.shape)
    np.copyto(test_image, image)


    ys, xs = mag_thresh.nonzero()
    angles = direction[ys,xs]
    rs = range(min_r, max_r)

    for r in rs:
        x0s = np.rint(np.concatenate([xs + r * np.cos(angles), xs - r * np.cos(angles)])).astype(int)
        y0s = np.rint(np.concatenate([ys + r * np.sin(angles), ys - r * np.sin(angles)])).astype(int)

        x0s_in_image = np.logical_and((x0s > 0), (x0s < width))
        y0s_in_image = np.logical_and((y0s > 0), (y0s < height))

        valid_indices = np.logical_and(x0s_in_image, y0s_in_image).nonzero()

        filtered_x0s = x0s[valid_indices]
        filtered_y0s = y0s[valid_indices]

        np.add.at(hough_space, (filtered_x0s, filtered_y0s, r), 1)


    # for y in range(height):
    #     for x in range(width):
    #         if mag_thresh[y, x] == 255:
    #             for r in range(min_r, max_r):
    #                 angle = direction[y, x]

    #                 # Note: We repeat the following for both positive and negative so that we consider both directions along gradient (one way pointing out of circle and one way pointing in)
    #                 # which we must do since there is no way to universally tell which way is towards circle centre based only on gradient direction (circle could be dark on light or light on dark)
    #                 for sign in [1, -1]:
    #                     # Calculate circle centre (x0, y0) using x, y, r, and angle
    #                     x0 = round(x + sign * r * np.cos(angle))
    #                     y0 = round(y + sign * r * np.sin(angle))
                        
    #                     # Check if circle centre is within bounds of image
    #                     x0_in_image = (x0 > 0) and (x0 < width)
    #                     y0_in_image = (y0 > 0) and (y0 < height)

    #                     # If circle centre is within bounds, cast a vote in the Hough space for this circle
    #                     if x0_in_image and y0_in_image:
    #                         hough_space[x0, y0, r] += 1
    

    # Display the Hough space
    hough_space_2d = hough_space.sum(axis=2) # Collapse 3rd dimension by summing r's
    hough_space_2d = hough_space_2d.T # Change shape from (x, y) to (y, x) to orient image correctly
    if output_stages:
        cv2.imwrite('hough-stage.jpg', hough_space_2d)
        input('Press key to continue...')

    # Threshold the Hough space
    hough_thresh = hough_space > thresh_h

    # Display the thresholded Hough space
    hough_thresh_2d = hough_thresh.sum(axis=2)
    hough_thresh_2d = hough_thresh_2d.T
    if output_stages:
        cv2.imwrite('hough-stage.jpg', normalise(hough_thresh_2d))
        input('Press key to continue...')

    # Get parameters of all circles found in thresholded Hough space
    # circles = []
    # for x0, row in enumerate(hough_thresh):
    #     for y0, col in enumerate(row):
    #         for r, is_in_image in enumerate(col):
    #             if is_in_image == 1:
    #                 circles.append((x0, y0, r))
    
    # Get parameters of all circles found in thresholded Hough space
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

    # Draw the found circles onto the original image
    for circle in found_circles:
        centre = (circle[0], circle[1])
        radius = circle[2]
        colour = (0, 0, 255) # colour in BGR format
        cv2.circle(image, centre, radius, colour, thickness=2)
    
    # Show image with circles
    if output_stages:
        cv2.imwrite('hough-stage.jpg', image)
        input('Press key to continue...')

    return found_circles


if __name__ == '__main__':
    # Load image
    image = cv2.imread('No_entry/NoEntry0.bmp', cv2.IMREAD_UNCHANGED)

    image = image[242:289, 157:203]

    cv2.imwrite('hough-stage.jpg', image)
    input('Press key to continue...')

    hough(image, thresh_s=60, thresh_h=8, min_r=20, max_r=100, min_centre_dist=30, output_stages=True)
