# Built in packages
import math
import sys

# Matplotlib will need to be installed if it isn't already. This is the only package allowed for this base part of the
# assignment.
from matplotlib import pyplot
from matplotlib.patches import Rectangle

# import our basic, light-weight png reader library
import imageIO.png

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

    print("read image width={}, height={}".format(image_width, image_height))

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

# Step 1.1
def computeRGBToGreyscale(pixel_array_r, pixel_array_g, pixel_array_b, image_width, image_height):
    greyscale_pixel_array = createInitializedGreyscalePixelArray(image_width, image_height, initValue=0)
    for y in range(image_height):
        for x in range(image_width):
            greyscale_pixel_array[y][x] = round(0.3 * pixel_array_r[y][x] + 0.6 * pixel_array_g[y][x] + 0.1 * pixel_array_b[y][x])

    return greyscale_pixel_array

# Step 1.2
def scaleTo0And255And5_95Percentile(pixel_array, image_width, image_height):
    scaled_pixel_array = createInitializedGreyscalePixelArray(image_width, image_height, initValue=0)
    alpha = 0.05 * image_width * image_height
    beta = 0.95 * image_width * image_height

    counts = [0] * 256

    for y in range(image_height):
        for x in range(image_width):
            counts[pixel_array[y][x]] += 1

    cum_counts = [0] * 256
    cum_counts[0] = counts[0]
    for i in range(1,256):
        cum_counts[i] = cum_counts[i-1] + counts[i]

    qa = 0
    for a in range(256):
        if cum_counts[a] > alpha:
            qa = a
            break

    qb = 0
    for b in range(255, -1, -1):
        if cum_counts[b] < beta:
            qb = b
            break

    # Edgecase detection
    if qa == qb:
        return scaled_pixel_array

    for y1 in range(image_height):
        for x1 in range(image_width):
            pixel = (255 / (qb - qa)) * (pixel_array[y1][x1] - qa)
            if pixel < 0:
                pixel = 0
            elif pixel > 255:
                pixel = 255
            scaled_pixel_array[y1][x1] = pixel
        
    return scaled_pixel_array


# Step 2 - compute the vertical and horizontal sobel filter
def computeVerticalEdgesSobelAbsolute(pixel_array, image_width, image_height):
    vert_edge_array = createInitializedGreyscalePixelArray(image_width, image_height, 0.0)
    
    for j in range(image_height):
        for i in range(image_width):
            if i == 0 or j == 0 or i == image_width - 1 or j == image_height - 1:
                continue
            
            sub = 0.0
            sub = sub - pixel_array[j - 1][i - 1]
            sub = sub - 2.0 * pixel_array[j][i - 1]
            sub = sub - pixel_array[j + 1][i - 1]
            sub = sub + pixel_array[j - 1][i + 1]
            sub = sub + 2.0 * pixel_array[j][i + 1]
            sub = sub + pixel_array[j + 1][i + 1]
            
            sub = sub / 8.0
            if sub < 0:
                vert_edge_array[j][i] = -1.0 * sub
            else:
                vert_edge_array[j][i] = sub 
            
    return vert_edge_array

def computeHorizontalEdgesSobelAbsolute(pixel_array, image_width, image_height):
    hori_edge_array = createInitializedGreyscalePixelArray(image_width, image_height, 0.0)
    
    for j in range(image_height):
        for i in range(image_width):
            if i == 0 or j == 0 or i == image_width - 1 or j == image_height - 1:
                continue
            
            sub = 0.0
            sub = sub - pixel_array[j + 1][i - 1]
            sub = sub - 2.0 * pixel_array[j + 1][i]
            sub = sub - pixel_array[j + 1][i + 1]
            sub = sub + pixel_array[j - 1][i - 1]
            sub = sub + 2.0 * pixel_array[j - 1][i]
            sub = sub + pixel_array[j - 1][i + 1]
            
            sub = sub / 8.0
            if sub < 0:
                hori_edge_array[j][i] = -1.0 * sub
            else:
                hori_edge_array[j][i] = sub 
            
    return hori_edge_array

def computeEdgesSobelAbsolute(pixel_array_x, pixel_array_y, image_width, image_height):
    edge_array = createInitializedGreyscalePixelArray(image_width, image_height, 0.0)
    for j in range(image_height):
        for i in range(image_width):
            if i == 0 or j == 0 or i == image_width - 1 or j == image_height - 1:
                continue

            gm = pixel_array_x[j][i] + pixel_array_y[j][i]
            edge_array[j][i] = gm

    return edge_array


# Step 3- compute StandardDeviationImage7x7
def computeStandardDeviationImage7x7(pixel_array, image_width, image_height):
    std_array = createInitializedGreyscalePixelArray(image_width, image_height, 0.0)
    
    for j in range(image_height):
        for i in range(image_width):
            if i < 3 or j < 3 or i > image_width - 4 or j > image_height - 4:
                continue
            
            mean_val = 0.0
            for x in range(i-3, i+4):
                for y in range(j-3,j+4):
                    mean_val = mean_val + pixel_array[y][x]
                    
            mean_val = mean_val / 49.0
            
            std = 0.0
            for a in range(i-3, i+4):
                for b in range(j-3,j+4):
                    std = std + (pixel_array[b][a] - mean_val) * (pixel_array[b][a] - mean_val)
            
            std = std / 49.0
            std = math.sqrt(std)
            
            std_array[j][i] = std
            
    return std_array


# Step 4 - compute the threshold values
def computeThresholdGE(pixel_array, threshold_value, image_width, image_height):
    threshold_array = createInitializedGreyscalePixelArray(image_width, image_height, 0)

    for y in range(image_height):
        for x in range(image_width):
            if pixel_array[y][x] < threshold_value:
                continue
            else:
                threshold_array[y][x] = 255

    return threshold_array


# Step 5.1 - compute the dilation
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


# Step 5.2 - compute the erosion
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


# Step 6 - compute connected component labelling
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
                    for dx, dy in ((1,0), (-1,0), (0,1), (0,-1)):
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

    return ccResult, component_labels


# Step 7 - get bounding boxes
def returnBBoxCoords(image, component_labels, image_width, image_height):
    if len(component_labels) <= 0:
        print("No region found!")
        return []

    bounding_box_list = sorted(component_labels, key=rightMostBox, reverse=True)
    return bounding_box_list

# Helper function for step7 that is key for sorting
def rightMostBox(box):
    return box[2]


def displayGreyscaleImage(image):
    fig, axs = pyplot.subplots(1, 1)
    axs.imshow(image, cmap='gray')
    pyplot.axis('off')
    pyplot.tight_layout()
    pyplot.show()


# This is our code skeleton that performs the road sign detection.
def main(input_path, output_path):
    # This is the default input image, you may want to test more images by add the image file name to the 'image_names' list.
    image_names = ['sign_5']

    for image_name in image_names:
        input_filename = f'./Images/easy/{image_name}.png'
        if TEST_MODE:
            input_filename = input_path
        # we read in the png file, and receive three pixel arrays for red, green and blue components, respectively
        # each pixel array contains 8 bit integer values between 0 and 255 encoding the color values
        (image_width, image_height, px_array_r, px_array_g, px_array_b) = readRGBImageToSeparatePixelArrays(input_filename)

        
        ##################################################################
        ##################################################################
        ##################################################################
        ## convert images to grayscale format
        image = computeRGBToGreyscale(px_array_r, px_array_g, px_array_b, image_width, image_height)
        
        
        ## compute images 5_95 percent
        image = scaleTo0And255And5_95Percentile(image, image_width, image_height)


        ### Edge Detection (Sobel Filter)###
        image_x = computeVerticalEdgesSobelAbsolute(image, image_width, image_height)
        image_y = computeHorizontalEdgesSobelAbsolute(image, image_width, image_height)

        # compute the image from sobel vertical and horizontal results
        image = computeEdgesSobelAbsolute(image_x, image_y, image_width, image_height)

        
        # apply Standard deviation filter
        image = computeStandardDeviationImage7x7(image, image_width, image_height)


        # apply the threshold to images, you can use threshold value as 31.
        image = computeThresholdGE(image, 31, image_width, image_height)

        
        # apply dilation and erosion, number of dilation and erosion are 3 and the kernel_radius is 4
        image = dilation(image, image_width, image_height, kernel_radius=4, num_of_iterations=3)
        image = erosion(image, image_width, image_height, kernel_radius=4, num_of_iterations=3)
        
        
        # compute the component labels for images
        image, component_labels = computeConnectedComponentLabeling(image, image_width, image_height)


        # find the bounding boxs of the images
        ############################################
        ### Bounding box coordinates information ###
        ### bounding_box[0] = min x ###
        ### bounding_box[1] = min y ###
        ### bounding_box[2] = max x ###
        ### bounding_box[3] = max y ###
        ############################################
        bounding_box_list = returnBBoxCoords(image, component_labels, image_width, image_height)
        print('Bounding box location:', bounding_box_list)

        ##################################################################
        ##################################################################
        ##################################################################
        
        px_array = px_array_r  # reassign this variable if want to display a colourful (RGB) image

        fig, axs = pyplot.subplots(1, 1)
        axs.imshow(px_array, aspect='equal')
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
            pyplot.imshow(px_array, cmap='gray', aspect='equal')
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
