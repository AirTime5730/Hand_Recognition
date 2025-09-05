import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Initialize MediaPipe Hands and drawing utilities
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Open cameras: one on top (index 0) and one in front (index 1)
cap_top = cv2.VideoCapture(0)
cap_front = cv2.VideoCapture(1)

if not cap_top.isOpened() or not cap_front.isOpened():
    print("Error: One or both cameras could not be opened.")
    exit()

# Stereo calibration parameters for top and front cameras
stereo_map_top = (np.eye(3), np.zeros((1, 5)))  # Intrinsic and distortion coefficients for top camera
stereo_map_front = (np.eye(3), np.zeros((1, 5)))  # Intrinsic and distortion coefficients for front camera

# Adjust rotation and translation for top-to-front configuration
stereo_rotation = np.array([
    [1, 0, 0],
    [0, 0, -1],
    [0, 1, 0]
])  # Top camera rotated to align with the front camera's coordinate system
stereo_translation = np.array([[0, -0.457, 0]])  # Top camera is 1.5 feet (45.7 cm) above the front camera

# Function to triangulate 3D points
def triangulate_points(points_top, points_front):
    projection_matrix_top = np.hstack((stereo_map_top[0], np.zeros((3, 1))))
    projection_matrix_front = np.hstack((stereo_map_front[0], stereo_translation.T))
    points_3d = cv2.triangulatePoints(
        projection_matrix_top,
        projection_matrix_front,
        points_top.T,
        points_front.T
    )
    points_3d /= points_3d[3]  # Normalize homogeneous coordinates
    return points_3d[:3].T

# Setup Matplotlib 3D plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.set_title('3D Hand Plot')

# Function to update the plot dynamically
def update_plot(points_3d):
    ax.cla()  # Clear the plot
    ax.set_title('3D Hand Plot')

    # Plot the 3D points
    for point in points_3d:
        ax.scatter(point[0], point[1], point[2], color='blue')

    # Adjust axis limits dynamically
    if len(points_3d) > 0:
        points_3d = np.array(points_3d)
        x_min, x_max = points_3d[:, 0].min(), points_3d[:, 0].max()
        y_min, y_max = points_3d[:, 1].min(), points_3d[:, 1].max()
        z_min, z_max = points_3d[:, 2].min(), points_3d[:, 2].max()
        ax.set_xlim([x_min - 0.1, x_max + 0.1])
        ax.set_ylim([y_min - 0.1, y_max + 0.1])
        ax.set_zlim([z_min - 0.1, z_max + 0.1])

    plt.pause(0.01)

# Initialize MediaPipe Hands for both views
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:
    while True:
        ret_top, frame_top = cap_top.read()
        ret_front, frame_front = cap_front.read()

        if not ret_top or not ret_front:
            print("Error: Failed to grab frames from one or both cameras.")
            break

        # Flip frames for a mirror effect
        frame_top = cv2.flip(frame_top, 1)
        frame_front = cv2.flip(frame_front, 1)

        # Convert frames to RGB
        rgb_top = cv2.cvtColor(frame_top, cv2.COLOR_BGR2RGB)
        rgb_front = cv2.cvtColor(frame_front, cv2.COLOR_BGR2RGB)

        # Process frames to detect hands
        results_top = hands.process(rgb_top)
        results_front = hands.process(rgb_front)

        points_top, points_front = [], []

        # Extract hand landmarks
        if results_top.multi_hand_landmarks and results_front.multi_hand_landmarks:
            for hand_landmarks in results_top.multi_hand_landmarks:
                for lm in hand_landmarks.landmark:
                    h, w, _ = frame_top.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    points_top.append([cx, cy])
                mp_drawing.draw_landmarks(frame_top, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            for hand_landmarks in results_front.multi_hand_landmarks:
                for lm in hand_landmarks.landmark:
                    h, w, _ = frame_front.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    points_front.append([cx, cy])
                mp_drawing.draw_landmarks(frame_front, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Ensure both cameras detect the same number of points
            if len(points_top) == len(points_front) and points_top:
                points_top = np.array(points_top, dtype=np.float32).reshape(-1, 2)
                points_front = np.array(points_front, dtype=np.float32).reshape(-1, 2)

                # Calculate 3D coordinates
                points_3d = triangulate_points(points_top, points_front)
                update_plot(points_3d)

        # Display frames
        cv2.imshow("Camera Top", frame_top)
        cv2.imshow("Camera Front", frame_front)

        # Break on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release resources
cap_top.release()
cap_front.release()
cv2.destroyAllWindows()
