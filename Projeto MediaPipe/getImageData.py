import cv2
import mediapipe as mp
import matplotlib.pyplot as plt
from PIL import Image
import random
import os
import itertools
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh


# Get image directory path
IMAGE_DIR = './images/'

# Get the class folders within the root directory
class_folders = os.listdir(IMAGE_DIR)

# Initialize a dictionary to store the class names and their corresponding image file paths
class_image_paths = {}

# Iterate over each class folder
for class_folder in class_folders:
    # Get the full path of the class folder
    class_folder_path = os.path.join(IMAGE_DIR, class_folder)
    
    # Check if the current item in the root directory is a folder
    if os.path.isdir(class_folder_path):
        # Get the image file paths within the class folder
        image_files = [os.path.join(class_folder_path, file) for file in os.listdir(class_folder_path)]
        # Store the class name and its image file paths in the dictionary
        class_image_paths[class_folder] = image_files
        

# Create a text file to save the face landmarks
output_file = open('face_landmarks.csv', 'w')

# Generate feature labels
numbers = [str(i) for i in range(1, 505)]
result = ','.join(numbers)
output_file.write(result + ',class\n')

# Create directory to save annotated images
output_dir = './annotated_images/'
os.makedirs(output_dir, exist_ok=True)

# Create a list of all output folders
output_folders = []
faceless = 0
# Process images
for class_ in class_image_paths:
    output_folders.append(output_dir+class_)

    print('============================================================')
    print('Processing images from: ', class_)
    print('============================================================')
    drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
    with mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5) as face_mesh:
        length = len(class_image_paths[class_])
        for idx, file in enumerate(class_image_paths[class_]):
            print(f'{idx +1}/{length}')
            image = cv2.imread(file)
            image = cv2.resize(image, (280, 280))
            # Convert the BGR image to RGB before processing.
            results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            # Print and draw face mesh landmarks on the image.
            if not results.multi_face_landmarks:
                # Delete faceless images from the dataset for a faster processing time on the next run
                faceless += 1
                os.remove(file)
                continue
            annotated_image = image.copy()

            # Save annotated image
            file_name = os.path.basename(file).split('.')[0]

            for face_landmarks in results.multi_face_landmarks:
                # Save face landmarks to the text file.
                if not results.multi_face_landmarks:
                    continue
                # Draw eyes
                mp_drawing.draw_landmarks(
                    image=annotated_image,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles
                    .get_default_face_mesh_contours_style()) 
                # Draw mouth
                mp_drawing.draw_landmarks(annotated_image, face_landmarks, mp_face_mesh.FACEMESH_LIPS,
                                          landmark_drawing_spec=None,
                                          connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())

            # Write landmarks to output file
            CONTOURS_INDEXES = list(set(itertools.chain(*mp_face_mesh.FACEMESH_CONTOURS)))
            for index in CONTOURS_INDEXES:
                landmark = face_landmarks.landmark[index]
                output_file.write(f'{landmark.x},{landmark.y},{landmark.z},')

            LIP_INDEXES = list(set(itertools.chain(*mp_face_mesh.FACEMESH_LIPS)))
            for index in LIP_INDEXES:
                landmark = face_landmarks.landmark[index]
                output_file.write(f'{landmark.x},{landmark.y},{landmark.z},')

            output_file.write(f'{class_} \n')
            os.makedirs(output_dir + class_, exist_ok=True)
            cv2.imwrite(output_dir + class_ + '/_annotated_' + file_name + '.png', annotated_image)

# Close the output file
output_file.close()
print(f'Faceless images: {faceless}')

# Show 9 random annotated image
num_rows = 3
num_cols = 3 
num_images = num_rows * num_cols

figures = []

all_file_names = []
for folder_path in output_folders:
    file_names = os.listdir(folder_path)
    all_file_names.extend(file_names)

random.shuffle(all_file_names)
random_files = random.sample(all_file_names, k=num_images)

figures = []
fig, axs = plt.subplots(num_rows, num_cols, figsize=(10, 6))

for i, file_name in enumerate(random_files):
    folder_path = next((folder for folder in output_folders if file_name in os.listdir(folder)), None)
    if folder_path:
        image_path = os.path.join(folder_path, file_name)
        image = Image.open(image_path)
        row = i // num_cols
        col = i % num_cols
        ax = axs[row][col]
        ax.imshow(image)
        folder_name = os.path.basename(folder_path)
        ax.set_title(folder_name)
        ax.axis("off")

plt.tight_layout()
figures.append(fig)

plt.show()