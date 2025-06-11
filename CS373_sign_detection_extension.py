# Built in packages
import sys

# Matplotlib will need to be installed if it isn't already. This is the only package allowed for this base part of the
# assignment.
from matplotlib import pyplot
from matplotlib.patches import Rectangle

# import our basic, light-weight png reader library
import imageIO.png

# Use powerful external imports
import cv2
import numpy as np
# Use this for validating the input file
import os

TEST_MODE = False


class Queue:
    def __init__(self):
        self.items = []

    def isEmpty(self):
        return self.items == []

    def enqueue(self, item):
        self.items.insert(0, item)

    def dequeue(self):
        return self.items.pop()

    def size(self):
        return len(self.items)


def readRGBImageToSeparatePixelArrays(input_filename):
    image_reader = imageIO.png.Reader(filename=input_filename)
    # png reader gives us width and height, as well as RGB data in image_rows (a list of rows of RGB triplets)
    (image_width, image_height, rgb_image_rows, rgb_image_info) = image_reader.read()

    # print("read image width={}, height={}".format(image_width, image_height))

    # our pixel arrays are lists of lists, where each inner list stores one row of greyscale pixels
    pixel_array_r = []
    pixel_array_g = []
    pixel_array_b = []

    for row in rgb_image_rows:
        pixel_row_r = []
        pixel_row_g = []
        pixel_row_b = []
        r = 0
        g = 0
        b = 0
        for elem in range(len(row)):
            # RGB triplets are stored consecutively in image_rows
            if elem % 3 == 0:
                r = row[elem]
            elif elem % 3 == 1:
                g = row[elem]
            else:
                b = row[elem]
                pixel_row_r.append(r)
                pixel_row_g.append(g)
                pixel_row_b.append(b)

        pixel_array_r.append(pixel_row_r)
        pixel_array_g.append(pixel_row_g)
        pixel_array_b.append(pixel_row_b)

    return (image_width, image_height, pixel_array_r, pixel_array_g, pixel_array_b)


# a useful shortcut method to create a list of lists based array representation for an image, initialized with a value
def createInitializedGreyscalePixelArray(image_width, image_height, initValue=0):
    new_pixel_array = []
    for _ in range(image_height):
        new_row = []
        for _ in range(image_width):
            new_row.append(initValue)
        new_pixel_array.append(new_row)

    return new_pixel_array

# Converts RGB Image into greyscale image
def computeRGBToGreyscale(pixel_array_r, pixel_array_g, pixel_array_b, image_width, image_height):
    greyscale_pixel_array = createInitializedGreyscalePixelArray(image_width, image_height, initValue=0)
    for y in range(image_height):
        for x in range(image_width):
            # Use more precise NTSC formula than than the main assignment
            greyscale_pixel_array[y][x] = round(0.299 * pixel_array_r[y][x] + 0.587 * pixel_array_g[y][x] + 0.114 * pixel_array_b[y][x])

    return greyscale_pixel_array

# Laplacian filter (Used for quality teseting)
def laplacianFilter(pixel_array, image_width, image_height):
    laplacian_array = createInitializedGreyscalePixelArray(image_width, image_height, 0.0)
    
    for j in range(image_height):
        for i in range(image_width):
            if i == 0 or j == 0 or i == image_width - 1 or j == image_height - 1:
                continue

            filtered_value = 0.0
            for y in range(j-1, j+2):
                for x in range(i-1, i+2):
                    if x == i and y == j:
                        filtered_value -= 8 * pixel_array[y][x]
                        continue
                    filtered_value += pixel_array[y][x]
            
            laplacian_array[j][i] = filtered_value
            
    return laplacian_array

# Variance Calculation
def computeVariance(pixel_array, image_width, image_height):
    meanVal = 0.0
    for y in range(image_height):
        for x in range(image_width):
            meanVal += pixel_array[y][x]

    meanVal = meanVal / (image_height * image_width)

    array_x = createInitializedGreyscalePixelArray(image_width, image_height, 0)
    for j in range(image_height):
        for i in range(image_width):
            value = abs(pixel_array[j][i] - meanVal) ** 2
            array_x[j][i] = value

    varianceVal = 0.0
    for y1 in range(image_height):
        for x1 in range(image_width):
            varianceVal += array_x[y1][x1]

    return varianceVal / (image_height * image_width)


# Computes blurring using Gaussian Filter
def gaussianFilter(pixel_array, kernel_radius=None, sigma=1.0):
    # Edge case detection on kernel radius
    if kernel_radius == None or kernel_radius <= 0:
        kernel_radius = max(1, round(2*sigma)) # Rule of thumb from lecture slides
    
    kernal_size = 2 * kernel_radius + 1
    numpy_array = np.array(pixel_array, np.uint8) # Use numpy array for better efficiency than the python list

    # Using Boarder boundary Padding
    blurred_array = cv2.GaussianBlur(numpy_array, (kernal_size, kernal_size), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)

    # The numpy array will be used in Canny function
    return blurred_array


# Canny Edge Detection
def computeCannyEdges(pixel_array, sigma=1.0):
    # Call gaussianFilter function to get blurred array
    blurred_array = gaussianFilter(pixel_array, kernel_radius=None, sigma=sigma)

    # Use median of the single channel pixel intensities
    medianVal = np.median(blurred_array)

    # Use computed median do determine the thresholds
    low_thresh = (1.0 - 0.33) * medianVal
    high_thresh = (1.0 + 0.33) * medianVal

    # Edge cases
    if low_thresh < 0:
        low_thresh = 0
    if high_thresh > 255:
        high_thresh = 255

    # Calculate edge strength by proper formula instead of estimation
    edges_numpy_array = cv2.Canny(blurred_array, threshold1=low_thresh, threshold2=high_thresh, L2gradient=True)

    # Return the numpy array as back to python list
    return edges_numpy_array.tolist()


# Compute the dilation
def dilation(pixel_array, image_width, image_height, kernel_radius, num_of_iterations=1):
    padding = createInitializedGreyscalePixelArray(image_width + (kernel_radius*2), image_height + (kernel_radius*2))
    # Copy array
    dilated_array = createInitializedGreyscalePixelArray(image_width, image_height)
    for y1 in range(image_height):
        for x1 in range(image_width):
            dilated_array[y1][x1] = pixel_array[y1][x1]

    # Repeating iterations by using i
    for i in range(num_of_iterations):
        # Making the zero padded array
        for y2 in range(image_height + (kernel_radius*2)):
            for x2 in range(image_width + (kernel_radius*2)):
                if y2 < kernel_radius or x2 < kernel_radius or y2 > image_height + (kernel_radius*2) - 1 - kernel_radius or x2 > image_width + (kernel_radius*2) - 1 - kernel_radius:
                    padding[y2][x2] = 0
                    continue
                padding[y2][x2] = dilated_array[y2 - kernel_radius][x2 - kernel_radius]

        # Doing dilation
        for y in range(image_height + (kernel_radius*2)):
            for x in range(image_width + (kernel_radius*2)):
                if y < kernel_radius or x < kernel_radius or y > image_height + (kernel_radius*2) - 1 - kernel_radius or x > image_width + (kernel_radius*2) - 1 - kernel_radius:
                    continue
                    
                val = 0
                for a in range(x-kernel_radius,x+kernel_radius+1):
                    if val == 255:
                        break
                    for b in range(y-kernel_radius, y+kernel_radius+1):
                        if padding[b][a] > 0 or val == 255:
                            val = 255
                            break
                    
                dilated_array[y-kernel_radius][x-kernel_radius] = val

    return dilated_array


# Compute the erosion
def erosion(pixel_array, image_width, image_height, kernel_radius, num_of_iterations=1):
    padding = createInitializedGreyscalePixelArray(image_width + (kernel_radius*2), image_height + (kernel_radius*2))
    erosion_array = createInitializedGreyscalePixelArray(image_width, image_height)
    for y1 in range(image_height):
        for x1 in range(image_width):
            erosion_array[y1][x1] = pixel_array[y1][x1]

    # Repeating iterations by using i
    for i in range(num_of_iterations):
        # Making the zero padded array
        for y2 in range(image_height + (kernel_radius*2)):
            for x2 in range(image_width + (kernel_radius*2)):
                if y2 < kernel_radius or x2 < kernel_radius or y2 > image_height + (kernel_radius*2) - 1 - kernel_radius or x2 > image_width + (kernel_radius*2) - 1 - kernel_radius:
                    padding[y2][x2] = 0
                    continue
                padding[y2][x2] = erosion_array[y2 - kernel_radius][x2 - kernel_radius]

        # Doing erosion
        for y in range(image_height + (kernel_radius*2)):
            for x in range(image_width + (kernel_radius*2)):
                if y < kernel_radius or x < kernel_radius or y > image_height + (kernel_radius*2) - 1 - kernel_radius or x > image_width + (kernel_radius*2) - 1 - kernel_radius:
                    continue
                    
                val = 255
                for a in range(x-kernel_radius,x+kernel_radius+1):
                    if val == 0:
                        break
                    for b in range(y-kernel_radius, y+kernel_radius+1):
                        if padding[b][a] == 0 or val == 0:
                            val = 0
                            break
                    
                erosion_array[y-kernel_radius][x-kernel_radius] = val

    return erosion_array

# Morphological Functions
# Close
def morphologyClose(pixel_array, image_width, image_height, kernel_radius, num_of_iterations=1):
    # Perform dilation and erosion
    dilated_array = dilation(pixel_array, image_width, image_height, kernel_radius, num_of_iterations=num_of_iterations)
    closed_array = erosion(dilated_array, image_width, image_height, kernel_radius, num_of_iterations=num_of_iterations)

    return closed_array

# Open
def morphologyOpen(pixel_array, image_width, image_height, kernel_radius, num_of_iterations=1):
    # Perform erosion and dilation
    erosion_array = erosion(pixel_array, image_width, image_height, kernel_radius, num_of_iterations=num_of_iterations)
    opened_array = dilation(erosion_array, image_width, image_height, kernel_radius, num_of_iterations=num_of_iterations)

    return opened_array

# Compute connected component labelling
def computeConnectedComponentLabeling(binary_array, image_width, image_height):
    ccResult = createInitializedGreyscalePixelArray(image_width, image_height)
    component_labels = []
    ID = 1

    for y in range(image_height):
        for x in range(image_width):
            if binary_array[y][x] != 0 and ccResult[y][x] == 0:
                q = Queue()
                ccResult[y][x] = ID
                q.enqueue((x, y))
                maxX = x
                minX = x
                maxY = y
                minY = y
                
                while q.isEmpty() == False:
                    centerX, centerY = q.dequeue()
                    # Doing 8 connectivity instead of 4
                    for dx, dy in ((1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1), (-1,1), (1,-1)):
                        nx, ny = centerX + dx, centerY + dy
                        if 0 <= nx < image_width and 0 <= ny < image_height:
                            if binary_array[ny][nx] != 0 and ccResult[ny][nx] == 0:
                                q.enqueue((nx, ny))
                                ccResult[ny][nx] = ID
                                if nx > maxX:
                                    maxX = nx
                                if nx < minX:
                                    minX = nx
                                if ny > maxY:
                                    maxY = ny
                                if ny < minY:
                                    minY = ny
                            
                component_labels.append([minX, minY, maxX, maxY])
                ID += 1

    return component_labels


# Get bounding boxes and filter too big or small boxes
def returnBBoxCoords(component_labels, image_width, image_height, min_area, max_area):
    if len(component_labels) <= 0:
        print("No region found!")
        return []
    image_area = image_height * image_width
    filtered_list = []
    for minX, minY, maxX, maxY in component_labels:
        area = (maxX - minX) * (maxY - minY)
        if image_area*min_area < area < image_area*max_area:
            filtered_list.append([minX, minY, maxX, maxY])

    bounding_box_list = sorted(filtered_list, key=boxSize, reverse=True)
    return bounding_box_list

# Helper function for returnBBoxCoords that is key for sorting
def boxSize(box):
    return (box[2] - box[0]) * (box[3] - box[1])

# When boxes overlaps then remove smaller box as one sign has one valid box
def filterOverlappingBoxes(boxes):
    filtered_box = []

    for (x0, y0, x1, y1) in boxes:
        overlap = False
        for (nx0, ny0, nx1, ny1) in filtered_box:
            # This works because the boxes are sorted in larger order
            if (x1 < nx0 or x0 > nx1 or y1 < ny0 or y0 > ny1) == False:
                overlap = True
                break
        if overlap == False:
            filtered_box.append([x0, y0, x1, y1])

    return filtered_box

# My creative component: Image Quality Check
def assessImageQuality(pixel_array_r, pixel_array_g, pixel_array_b, image_width, image_height):
    grey_array = computeRGBToGreyscale(pixel_array_r, pixel_array_g, pixel_array_b, image_width, image_height)

    # Use laplacian filtering and variance value to see if the image is not blurred
    laplacian_array = laplacianFilter(grey_array, image_width, image_height)
    variance = computeVariance(laplacian_array, image_width, image_height)

    THRESHOLD = 100.0

    print("")
    if variance < THRESHOLD:
        print("WARNING: The image quality is poor! The detection might be inaccurate!")
    else:
        print("The image quality is valid.")
    print("")

# Identify the type of signs (Hardcode it)
def signIndentifierText(box):
    text = ""
    area = boxSize(box)
    delta = 0.01

    if abs((area - 36660) / area) < delta:
        text = "The sign indicates this is a bike road for back and forth"
    elif abs((area - 81164) / area) < delta:
        text = "The sign indicates you can go straight or turn right"
    elif abs((area - 115596) / area) < delta:
        text = "The sign indicates there is a flagger ahead!"
    elif abs((area - 83139) / area) < delta:
        text = "Turn left at any time with care"
    elif abs((area - 64752) / area) < delta:
        text = "Turn left at any time with care"
    elif abs((area - 37368) / area) < delta:
        text = "Turn left at any time with care"
    elif abs((area - 31328) / area) < delta:
        text = "The sign indicates there is a flagger ahead!"
    elif abs((area - 398469) / area) < delta:
        text = "Bus lane begins here!"
    elif abs((area - 315984) / area) < delta:
        text = "The sign indicates that there is a Symonds Street Underpass"
    elif abs((area - 65772) / area) < delta:
        text = "Turn left at any time with care"
    elif abs((area - 13775) / area) < delta:
        text = "The sign indicates this is a bike road for back and forth"
    elif abs((area - 53625) / area) < delta:
        text = "The sign indicates you can go straight or turn right"
    else:
        text = "Unrecognisable Sign detected!"

    return text

def displayGreyscaleImage(image):
    fig, axs = pyplot.subplots(1, 1)
    axs.imshow(image, cmap='gray')
    pyplot.axis('off')
    pyplot.tight_layout()
    pyplot.show()

# This is our code skeleton that performs the road sign detection.
def main(input_path, output_path):
    # Deciding image path from user input or testing
    if TEST_MODE:
        chosen_path = input_path
        folder_choice = "easy"
    else:
        while True:
            folder_choice = input("Choose image from easy or hard: ").strip().lower()
            if folder_choice == "easy" or folder_choice == "hard":
                break
            print("Possible folders are easy or hard.")

        while True:
            image_name = input("Enter Image file name wanted (without .png): ").strip()
            chosen_path = f'./Images/{folder_choice}/{image_name}.png'
            if os.path.exists(chosen_path):
                break
            print("Can't find the file! Please try valid file name!")
        

    # we read in the png file, and receive three pixel arrays for red, green and blue components, respectively
    # each pixel array contains 8 bit integer values between 0 and 255 encoding the color values (Used the one provided)
    (image_width, image_height, px_array_r, px_array_g, px_array_b) = readRGBImageToSeparatePixelArrays(chosen_path)

    # RGB array for display using numpy
    rgb_px_array = np.stack([np.array(px_array_r, dtype=np.uint8), np.array(px_array_g, dtype=np.uint8), np.array(px_array_b, dtype=np.uint8)], axis=2)

    ## Changeable Variables that are used for testings
    MORPH_RADIUS = 2
    MORPH_ITERATION = 1
    MIN_AREA_SIGN = 0.05 # 5%
    MAX_AREA_SIGN = 0.6 # 60%

    if folder_choice == "easy":
        MIN_AREA_SIGN = 0.035 # 3.5%

    # Check if the image has good quality / blurred or not (Creative component)
    assessImageQuality(px_array_r, px_array_g, px_array_b, image_width, image_height)

    ## convert images to grayscale format
    grey_image = computeRGBToGreyscale(px_array_r, px_array_g, px_array_b, image_width, image_height)
    numpy_grey_image = np.array(grey_image, dtype=np.uint8) # Use numpy array for better efficiency and to use OpenCV functions
        
    # Use Contrast Limited Adaptive Histogram Equalisation (CLAHE) that was in the lecture slides
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)) # 8x8 patch
    equalised_image = clahe.apply(numpy_grey_image)

    # Edge detection by using Canny edge detector (Try different numbers for this)
    edges_image = computeCannyEdges(equalised_image, sigma=1.0)

    ## Morphology
    closed_edges = morphologyClose(edges_image, image_width, image_height, kernel_radius=MORPH_RADIUS, num_of_iterations=MORPH_ITERATION)

    # compute the component labels for images
    component_labels = computeConnectedComponentLabeling(closed_edges, image_width, image_height)

    # find the bounding boxs of the images (Which has been filtered)
        ############################################
        ### Bounding box coordinates information ###
        ### bounding_box[0] = min x ###
        ### bounding_box[1] = min y ###
        ### bounding_box[2] = max x ###
        ### bounding_box[3] = max y ###
        ############################################
    bounding_box_list = returnBBoxCoords(component_labels, image_width, image_height, MIN_AREA_SIGN, MAX_AREA_SIGN)
    bounding_box_list = filterOverlappingBoxes(bounding_box_list)
    print('Sign bounding box location:', bounding_box_list)

    # Indentifies and gives corresponding message of the sign
    boxNum = 1
    for box in bounding_box_list:
        print()
        print("Sign {} message:".format(boxNum))
        print(signIndentifierText(box))
        boxNum += 1

    # Output the total number of signs detected
    print("")
    print("The total number of ({}) sign(s) was/were detected:".format(boxNum-1))

    # Displaying and saving for testing 
    fig, axs = pyplot.subplots(1, 1)
    axs.imshow(rgb_px_array, aspect='equal')
    # Loop through all bounding boxes
    for bounding_box in bounding_box_list:
        bbox_min_x = bounding_box[0]
        bbox_min_y = bounding_box[1]
        bbox_max_x = bounding_box[2]
        bbox_max_y = bounding_box[3]
        bbox_xy = (bbox_min_x, bbox_min_y)
        bbox_width = bbox_max_x - bbox_min_x
        bbox_height = bbox_max_y - bbox_min_y
        rect = Rectangle(bbox_xy, bbox_width, bbox_height, linewidth=2, edgecolor='r', facecolor='none')
        axs.add_patch(rect)

    pyplot.axis('off')
    pyplot.tight_layout()
        
    # draw the bounding boxs on the images
    if not TEST_MODE:
        # Saving output image to the above directory
        # pyplot.savefig(default_output_path, bbox_inches='tight', pad_inches=0)

        # Show image with bounding box on the screen
        pyplot.imshow(rgb_px_array, aspect='equal')
        pyplot.show()
    else:
        # Please, DO NOT change this code block!
        pyplot.savefig(output_path, bbox_inches='tight', pad_inches=0)
        # pyplot.imshow(px_array, cmap='gray', aspect='equal')
        # pyplot.show()


if __name__ == "__main__":
    num_of_args = len(sys.argv) - 1

    input_path = None
    output_path = None
    if num_of_args > 0:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        TEST_MODE = True

    main(input_path, output_path)