import cv2
from ultralytics import YOLO
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import torch

try:
    matplotlib.use('TkAgg')  # Fast backend for blitting
except Exception:
    pass

try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception:
    pass


def select_torch_device():
    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass

    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass

    return "cpu"

def compute_angle(start, mid, end):
    vector1 = mid-start
    vector2 = end-mid
    dot_product = np.dot(vector1, vector2)
    mag_v1 = np.linalg.norm(vector1)
    mag_v2 = np.linalg.norm(vector2)

    if (mag_v1 == 0) or (mag_v2 == 0):
        return 0.0

    cos_angle = dot_product / (mag_v1 * mag_v2)
    angle_rad = np.arccos(np.clip(cos_angle, -1.0, 1.0)) #clip sets cos_angle range (radians) within [-1, 1]
    angle_deg = np.degrees(angle_rad)
    return angle_deg

def compute_iou(box1, box2):
    """Compute IoU (Intersection over Union) between two bounding boxes.
    Boxes format: [x1, y1, x2, y2]"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Compute intersection area
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    inter_width = max(0, inter_x_max - inter_x_min)
    inter_height = max(0, inter_y_max - inter_y_min)
    inter_area = inter_width * inter_height
    
    # Compute union area
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area

# ============ OUTLIER DETECTION TOGGLE ============
# Set to True to enable outlier filtering, False to disable
USE_OUTLIER_DETECTION = False
# ==================================================

def is_outlier(value, data_list, threshold=5.0):
    """Detect outliers using Modified Z-score (MAD method)"""
    if not USE_OUTLIER_DETECTION:  # Easy toggle
        return False
    
    if len(data_list) < 20:  # Don't filter outliers for first 20 points
        return False
    
    recent_data = np.array(data_list[-20:])  # Use last 20 points for context
    median = np.median(recent_data)
    mad = np.median(np.abs(recent_data - median))
    
    if mad == 0:
        # If MAD is 0, use standard deviation as fallback
        std = np.std(recent_data)
        if std == 0:
            return False
        return abs(value - median) > threshold * std
    
    modified_z_score = 0.6745 * (value - median) / mad
    return abs(modified_z_score) > threshold

class PoseEstimation:
    #joints is a list of keypoints to analyze
    def __init__(self, video_name_1, video_name_2, joints, inf_size=480):
        self.model = YOLO("yolov8s-pose.pt")
        # Optimize model for speed
        self.model.fuse()  # Fuse Conv2D and BatchNorm layers
        self.alljoints = {"right_elbow": [10, 8, 6],
                       "right_shoulder": [8, 6, 12],
                       "left_elbow": [9, 7, 5],
                       "left_shoulder": [7, 5, 11],
                       "right_hip": [6, 12, 14],
                       "right_knee": [12, 14, 16],
                       "left_hip": [5, 11, 13],
                       "left_knee": [11, 13, 15],
                       "right_shoulder_2": [8, 6, 5],
                       "left_shoulder_2": [7, 5, 6],
                       "right_hip_2": [14, 12, 11],
                       "left_hip_2": [13, 11, 12]}
        self.joints = joints  # Store joints list
        # Build active_keypoints from joints list
        self.active_keypoints = []
        for joint in joints:
            if joint in self.alljoints:
                self.active_keypoints.extend(self.alljoints[joint])
        # Remove duplicates while preserving order
        seen = set()
        self.active_keypoints = [x for x in self.active_keypoints if not (x in seen or seen.add(x))]

        """
        keypoint joints (dict):
        see keypoints.png

        upper body:
        10-8-6: right elbow
        8-6-12: right shoulder (hip) 
        9-7-5: left elbow
        7-5-11: left shoulder (hip)

        lower body:
        6-12-14: right hip
        12-14-16: right knee
        5-11-13: left hip
        11-13-15: left knee

        niche:
        8-6-5: right shoulder (upper torso) (niche, front-back)
        7-5-6: left shoulder (upper torso) (niche, front-back)
        14-12-11: right hip/leg (niche, front-back)
        13-11-12: left hip/leg (niche, front-back)
        """

        self.video_path_1 = video_name_1
        self.video_path_2 = video_name_2
        self.scale1 = 0.45
        self.scale2 = 0.45
        self.vidloc = [[1200, 0], [1200, 500]]  # x,y positions of video windows, lines 246 and 249
        self.inference_size = inf_size  # input video resolution (max) or less for speed, low input size more accurate bc close videos, must be multiple of 32
        
        # Try to use Apple GPU, then CUDA, then CPU
        try:
            self.device = select_torch_device()
            
            print("\nCUDA Status")
            if self.device == 'mps':
                print("MPS Available: True")
                print("Using device: mps (Apple Silicon) ✓")
            elif self.device == 'cuda':
                print("CUDA Available: True")
                print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
                print(f"CUDA Version: {torch.version.cuda}")
                print(f"Using device: {self.device} ✓")
            else:
                print("CUDA Available: False")
                print(f"Using device: {self.device} (CPU mode)")
            print("\n")
        except Exception as e:
            self.device = 'cpu'
            print(f"\nCUDA Status")
            print(f"CUDA check failed: {e}")
            print(f"Using device: cpu (fallback)")
            print("\n")

    def analyze_pose(self, show_angle=False):
        if show_angle:
            num_joints = len(self.joints)
            # Create data lists for each joint for both videos
            angles1 = [[] for _ in range(num_joints)]
            angles2 = [[] for _ in range(num_joints)]
            time1 = []
            time2 = []
            
            # Setup matplotlib with blitting - dynamically create subplots
            plt.ion()  # Interactive mode
            nrows = 2  # Always 2 rows (one for each video)
            ncols = num_joints
            fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 6))  # Dynamic figure size
            if num_joints == 1:
                axes = axes.reshape(2, 1)  # Ensure 2D array for single column
            fig.suptitle("Joint Angles Over Time", fontsize=12)
            
            # Configure subplots dynamically with initial limits and smaller fonts
            lines1 = []  # Lines for video 1
            lines2 = []  # Lines for video 2
            colors = ['b', 'r', 'g', 'orange', 'purple', 'brown', 'pink', 'cyan']
            
            for col_idx, joint_name in enumerate(self.joints):
                # Video 1 subplot (top row)
                ax1 = axes[0, col_idx]
                ax1.set_title(f"Video 1 - {joint_name.replace('_', ' ').title()}", fontsize=9)
                ax1.set_xlabel("Time (s)", fontsize=8)
                ax1.set_ylabel("Angle (degrees)", fontsize=8)
                ax1.tick_params(labelsize=7)
                ax1.set_xlim(0, 20)
                ax1.set_ylim(0, 180)
                ax1.grid(True)
                line1, = ax1.plot([], [], color=colors[col_idx % len(colors)], linewidth=2)
                lines1.append(line1)
                
                # Video 2 subplot (bottom row)
                ax2 = axes[1, col_idx]
                ax2.set_title(f"Video 2 - {joint_name.replace('_', ' ').title()}", fontsize=9)
                ax2.set_xlabel("Time (s)", fontsize=8)
                ax2.set_ylabel("Angle (degrees)", fontsize=8)
                ax2.tick_params(labelsize=7)
                ax2.set_xlim(0, 20)
                ax2.set_ylim(0, 180)
                ax2.grid(True)
                line2, = ax2.plot([], [], color=colors[col_idx % len(colors)], linewidth=2)
                lines2.append(line2)
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.pause(0.001)  # Allow window to appear
            fig.canvas.draw()

            # Initialize plot update tracking (only used if show_angle is True)
            update_interval = 0  # Counter for plot updates
            PLOT_UPDATE_FREQUENCY = 5  # Update plot every N frames, increases efficiency significantly w/ slower updates
        
        frame_count1 = 0
        frame_count2 = 0
        frame_relevant = 99999999999 #video cutoff
        color = (0, 255, 0)
        
        # Target person tracking variables
        target_bbox1 = None  # Target person bounding box for video 1
        target_bbox2 = None  # Target person bounding box for video 2
        target_locked1 = False  # Whether target is locked for video 1
        target_locked2 = False  # Whether target is locked for video 2
        iou_threshold = 0.3  # Minimum IoU to consider same person
        
        import time
        last_frame_time = time.time()

        cap1 = cv2.VideoCapture(self.video_path_1)
        cap2 = cv2.VideoCapture(self.video_path_2)
        
        # Check if videos opened successfully
        if not cap1.isOpened():
            print(f"ERROR: Could not open video 1: {self.video_path_1}")
            return
        if not cap2.isOpened():
            print(f"ERROR: Could not open video 2: {self.video_path_2}")
            return
        
        # Get video lengths and set x-axis limits
        fps1 = cap1.get(cv2.CAP_PROP_FPS)
        fps2 = cap2.get(cv2.CAP_PROP_FPS)
        target_fps = min(fps1, fps2)  # Use slower video's FPS for smooth playback
        frame_delay = 1.0 / target_fps if target_fps > 0 else 1.0/30.0  # Target frame delay in seconds
        frame_count_total1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count_total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
        duration1 = frame_count_total1 / fps1 if fps1 > 0 else 20
        duration2 = frame_count_total2 / fps2 if fps2 > 0 else 20
        max_duration = max(duration1, duration2)
        
        print(f"\nVideo Info")
        print(f"Video 1: {self.video_path_1}")
        print(f"  FPS: {fps1:.2f}, Frames: {frame_count_total1}, Duration: {duration1:.2f}s")
        print(f"Video 2: {self.video_path_2}")
        print(f"  FPS: {fps2:.2f}, Frames: {frame_count_total2}, Duration: {duration2:.2f}s")
        print(f"Target playback FPS: {target_fps:.2f} (frame delay: {frame_delay*1000:.1f}ms)")
        print(f"Graph x-axis set to: 0 to {max_duration:.2f}s")
        print("\n")
        
        # Set x-axis limits based on video length for all subplots
        if show_angle:
            for col_idx in range(num_joints):
                axes[0, col_idx].set_xlim(0, max_duration)
                axes[1, col_idx].set_xlim(0, max_duration)
            fig.canvas.draw()
        
        print(f"Successfully opened videos")
        
        cv2.namedWindow("Video1", cv2.WINDOW_NORMAL)
        cv2.moveWindow("Video1", self.vidloc[0][0], self.vidloc[0][1])  #1200 50
        cv2.setMouseCallback("Video1", lambda event, x, y, flags, param: exit() if event == cv2.EVENT_LBUTTONDOWN else None)
        cv2.namedWindow("Video2", cv2.WINDOW_NORMAL)
        cv2.moveWindow("Video2", self.vidloc[1][0], self.vidloc[1][1])  #1200 550
        cv2.setMouseCallback("Video2", lambda event, x, y, flags, param: exit() if event == cv2.EVENT_LBUTTONDOWN else None)
        
        # Set window sizes once at the start
        ret1_test, frame1_test = cap1.read()
        if ret1_test:
            window_w1 = int(frame1_test.shape[1] * self.scale1)
            window_h1 = int(frame1_test.shape[0] * self.scale1)
            cv2.resizeWindow("Video1", window_w1, window_h1)
            cap1.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            print("ERROR: Could not read first frame from video 1")
        
        ret2_test, frame2_test = cap2.read()
        if ret2_test:
            window_w2 = int(frame2_test.shape[1] * self.scale2)
            window_h2 = int(frame2_test.shape[0] * self.scale2)
            cv2.resizeWindow("Video2", window_w2, window_h2)
            cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            print("ERROR: Could not read first frame from video 2")

        paused = False
        ret1 = True
        ret2 = True
        
        while True:
            if not paused:
                ret1, frame1 = cap1.read()
                ret2, frame2 = cap2.read()

            # stop if both are finished
            if not ret1 and not ret2:
                break

            #video 1
            if ret1:
                if not paused:
                    frame_count1 += 1

                    if frame_count1 < frame_relevant:
                        relevant1 = frame1[:, :]
                        results1 = self.model(relevant1, verbose=False, imgsz=self.inference_size, 
                                             device=self.device, conf=0.5, iou=0.7, max_det=5)

                        try:
                            # Get all detections
                            all_keypoints = results1[0].keypoints.xy.cpu().numpy()
                            all_boxes = results1[0].boxes.xyxy.cpu().numpy()
                            
                            # Select the target person
                            keypoints1 = None
                            current_bbox = None
                            
                            if len(all_keypoints) == 0:
                                # No detection, skip this frame
                                raise Exception("No person detected")
                            
                            if not target_locked1:
                                # First detection - lock onto this person
                                keypoints1 = all_keypoints[0]
                                target_bbox1 = all_boxes[0]
                                target_locked1 = True
                                current_bbox = target_bbox1
                                cv2.putText(frame1, "TARGET LOCKED", (50, 50), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                                print(f"Video 1: Target person locked at frame {frame_count1}")
                            else:
                                # Find detection that matches target (highest IoU)
                                best_iou = 0
                                best_idx = -1
                                
                                for idx, box in enumerate(all_boxes):
                                    iou = compute_iou(target_bbox1, box)
                                    if iou > best_iou:
                                        best_iou = iou
                                        best_idx = idx
                                
                                if best_iou >= iou_threshold:
                                    # Found matching person
                                    keypoints1 = all_keypoints[best_idx]
                                    current_bbox = all_boxes[best_idx]
                                    target_bbox1 = current_bbox  # Update target bbox
                                else:
                                    # Lost track - skip this frame
                                    raise Exception("Target person not found")
                            
                            # Draw tracking box
                            if current_bbox is not None:
                                x1, y1, x2, y2 = current_bbox.astype(int)
                                cv2.rectangle(frame1, (x1, y1), (x2, y2), (0, 255, 255), 3)
                                cv2.putText(frame1, "TARGET", (x1, y1-10), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                            # Draw Keypoints - draw each joint's structure
                            for joint_name in self.joints:
                                joint_keypoints = self.alljoints[joint_name]
                                # Draw lines connecting the 3 points of each joint
                                for i in range(len(joint_keypoints)-1):
                                    pt1 = tuple(keypoints1[joint_keypoints[i]].astype(int))
                                    pt2 = tuple(keypoints1[joint_keypoints[i+1]].astype(int))
                                    cv2.line(frame1, pt1, pt2, color, 8)
                                    cv2.circle(frame1, pt1, 10, color, -1)
                                # Draw circle for the last point
                                last_pt = tuple(keypoints1[joint_keypoints[-1]].astype(int))
                                cv2.circle(frame1, last_pt, 10, color, -1)

                            if show_angle:
                                # Calculate angles for each joint dynamically
                                current_angles = []
                                for joint_idx, joint_name in enumerate(self.joints):
                                    joint_keypoints = self.alljoints[joint_name]
                                    angle = compute_angle(
                                        keypoints1[joint_keypoints[0]],
                                        keypoints1[joint_keypoints[1]],
                                        keypoints1[joint_keypoints[2]]
                                    )
                                    current_angles.append(angle)
                                    # Display on frame
                                    cv2.putText(frame1, f"{joint_name}: {int(angle)}", 
                                              (300, 300 + joint_idx*50), 
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                                
                                # Add angles (with optional outlier detection)
                                all_valid = all(not is_outlier(angle, angles1[i]) 
                                              for i, angle in enumerate(current_angles))
                                if all_valid:
                                    for i, angle in enumerate(current_angles):
                                        angles1[i].append(angle)
                                    if len(time1) == 0 or len(time1) == len(angles1[0]) - 1:
                                        time1.append(frame_count1 / fps1)
                        except Exception:
                            pass

                cv2.imshow("Video1", frame1)


            #video 2
            if ret2:
                if not paused:
                    frame_count2 += 1

                    if frame_count2 < frame_relevant:
                        relevant2 = frame2[:, :]
                        results2 = self.model(relevant2, verbose=False, imgsz=self.inference_size,
                                             device=self.device, conf=0.5, iou=0.7, max_det=5)

                        try:
                            # Get all detections
                            all_keypoints = results2[0].keypoints.xy.cpu().numpy()
                            all_boxes = results2[0].boxes.xyxy.cpu().numpy()
                            
                            # Select the target person
                            keypoints2 = None
                            current_bbox = None
                            
                            if len(all_keypoints) == 0:
                                # No detection, skip this frame
                                raise Exception("No person detected")
                            
                            if not target_locked2:
                                # First detection - lock onto this person
                                keypoints2 = all_keypoints[0]
                                target_bbox2 = all_boxes[0]
                                target_locked2 = True
                                current_bbox = target_bbox2
                                cv2.putText(frame2, "TARGET LOCKED", (50, 50), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                                print(f"Video 2: Target person locked at frame {frame_count2}")
                            else:
                                # Find detection that matches target (highest IoU)
                                best_iou = 0
                                best_idx = -1
                                
                                for idx, box in enumerate(all_boxes):
                                    iou = compute_iou(target_bbox2, box)
                                    if iou > best_iou:
                                        best_iou = iou
                                        best_idx = idx
                                
                                if best_iou >= iou_threshold:
                                    # Found matching person
                                    keypoints2 = all_keypoints[best_idx]
                                    current_bbox = all_boxes[best_idx]
                                    target_bbox2 = current_bbox  # Update target bbox
                                else:
                                    # Lost track - skip this frame
                                    raise Exception("Target person not found")
                            
                            # Draw tracking box
                            if current_bbox is not None:
                                x1, y1, x2, y2 = current_bbox.astype(int)
                                cv2.rectangle(frame2, (x1, y1), (x2, y2), (0, 255, 255), 3)
                                cv2.putText(frame2, "TARGET", (x1, y1-10), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                            # Draw Keypoints - draw each joint's structure
                            for joint_name in self.joints:
                                joint_keypoints = self.alljoints[joint_name]
                                # Draw lines connecting the 3 points of each joint
                                for i in range(len(joint_keypoints)-1):
                                    pt1 = tuple(keypoints2[joint_keypoints[i]].astype(int))
                                    pt2 = tuple(keypoints2[joint_keypoints[i+1]].astype(int))
                                    cv2.line(frame2, pt1, pt2, color, 8)
                                    cv2.circle(frame2, pt1, 10, color, -1)
                                # Draw circle for the last point
                                last_pt = tuple(keypoints2[joint_keypoints[-1]].astype(int))
                                cv2.circle(frame2, last_pt, 10, color, -1)

                            if show_angle:
                                # Calculate angles for each joint dynamically
                                current_angles = []
                                for joint_idx, joint_name in enumerate(self.joints):
                                    joint_keypoints = self.alljoints[joint_name]
                                    angle = compute_angle(
                                        keypoints2[joint_keypoints[0]],
                                        keypoints2[joint_keypoints[1]],
                                        keypoints2[joint_keypoints[2]]
                                    )
                                    current_angles.append(angle)
                                    # Display on frame
                                    cv2.putText(frame2, f"{joint_name}: {int(angle)}", 
                                              (300, 300 + joint_idx*50), 
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                                
                                # Add angles (with optional outlier detection)
                                all_valid = all(not is_outlier(angle, angles2[i]) 
                                              for i, angle in enumerate(current_angles))
                                if all_valid:
                                    for i, angle in enumerate(current_angles):
                                        angles2[i].append(angle)
                                    if len(time2) == 0 or len(time2) == len(angles2[0]) - 1:
                                        time2.append(frame_count2 / fps2)
                        except Exception:
                            pass

                cv2.imshow("Video2", frame2)

            # Update live plot every N frames (not every frame!)
            if show_angle and len(time1) > 0 and not paused:
                update_interval += 1
                if update_interval >= PLOT_UPDATE_FREQUENCY:
                    update_interval = 0  # Reset counter
                    try:
                        # Update line data for each joint
                        for i in range(num_joints):
                            if len(angles1[i]) > 0:
                                lines1[i].set_data(time1, angles1[i])
                            if len(time2) > 0 and len(angles2[i]) > 0:
                                lines2[i].set_data(time2, angles2[i])
                        
                        # X-axis is already set to full video duration
                        
                        # Redraw efficiently
                        fig.canvas.draw_idle()
                        fig.canvas.flush_events()
                    except Exception:
                        pass

            # Frame rate limiting for smooth playback
            if not paused:
                elapsed = time.time() - last_frame_time
                sleep_time = frame_delay - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                last_frame_time = time.time()
            
            # Process events for both windows
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):  # Spacebar to pause/unpause
                paused = not paused
                print(f"{'Paused' if paused else 'Resumed'}")
                last_frame_time = time.time()  # Reset timing when unpausing

            # update plots if requested
            # if show_angle:
            #     #ax11.clear(); ax12.clear(); ax21.clear(); ax22.clear()

            #     if time1:
            #         ax11.plot(time1, shoulder1, color='blue', marker='o', label='Video1 S')
            #         ax12.plot(time1, elbow1, color='red', marker='o', label='Video1 E')
            #     if time2:
            #         ax21.plot(time2, shoulder2, color='green', marker='o', label='Video2 S')
            #         ax22.plot(time2, elbow2, color='orange', marker='o', label='Video2 E')

            #     #ax11.legend(); ax12.legend(); ax21.legend(); ax22.legend()
            #     plt.tight_layout(rect=[0, 0.03, 1, 0.95]) #adjust subplots to fit suptitle
            #     # plt.draw(); 
            #     # plt.pause(0.001)

            #     #safer GUI update
            #     try:
            #         fig.canvas.draw_idle()
            #         fig.canvas.flush_events()
            #     except Exception:
            #         plt.pause(0.001)

        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()

        # Keep live plot open and show statistics
        if show_angle and time1 and time2:
            plt.ioff()  # Turn off interactive mode
            
            # print("\Statistics")
            # print(f"Video 1 Shoulder - Mean: {np.mean(shoulder1):.2f}, Std: {np.std(shoulder1):.2f}")
            # print(f"Video 1 Elbow - Mean: {np.mean(elbow1):.2f}, Std: {np.std(elbow1):.2f}")
            # print(f"Video 2 Shoulder - Mean: {np.mean(shoulder2):.2f}, Std: {np.std(shoulder2):.2f}")
            # print(f"Video 2 Elbow - Mean: {np.mean(elbow2):.2f}, Std: {np.std(elbow2):.2f}")
            
            plt.show()  # Keep the live plot window open


def run(show_angle):
    # Example: Pass list of joints to analyze
    joints_to_analyze = ["right_elbow", "right_shoulder", "left_elbow", "left_shoulder", "right_shoulder_2", "left_shoulder_2"]
    #all joints:
    """
    upper body:
    10-8-6: right_elbow
    8-6-12: right_shoulder (hip) 
    9-7-5: left_elbow
    7-5-11: left_shoulder (hip)

    lower body:
    6-12-14: right_hip
    12-14-16: right_knee
    5-11-13: left_hip
    11-13-15: left_knee

    niche:
    8-6-5: right_shoulder_2 (shoulders)
    7-5-6: left_shoulder_2 (shoulders)
    14-12-11: right_hip_2 (hips)
    13-11-12: left_hip_2 (hips)
    """

    pe = PoseEstimation("football_bad_form_8.mp4", "football_good_form_8.mp4", joints_to_analyze, 320) #use multiples of 32 for inference size, higher is more accurate but slower, 608 is good for close videos, 320 is good for far videos
    #pe = PoseEstimation("badminton3/processed_Correct-1.mp4", "badminton3/processed_Incorrect-A-1.mp4", joints_to_analyze, 320)
    pe.analyze_pose(show_angle=show_angle)

if __name__ == "__main__":
    run(True)
