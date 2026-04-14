import cv2
import numpy as np
from ultralytics import YOLO
import torch
from collections import deque
import time

# SORT Tracker Implementation
class KalmanBoxTracker:
    def __init__(self, bbox):
        self.kf = cv2.KalmanFilter(7, 4, 0)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0, 0, 0, 0],
                                            [0, 1, 0, 0, 0, 0, 0],
                                            [0, 0, 1, 0, 0, 0, 0],
                                            [0, 0, 0, 1, 0, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 0, 0, 1, 0, 0],
                                           [0, 1, 0, 0, 0, 1, 0],
                                           [0, 0, 1, 0, 0, 0, 1],
                                           [0, 0, 0, 1, 0, 0, 0],
                                           [0, 0, 0, 0, 1, 0, 0],
                                           [0, 0, 0, 0, 0, 1, 0],
                                           [0, 0, 0, 0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(7, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.time_since_update = 0
        self.update(bbox)
    
    def update(self, bbox):
        self.kf.correct(bbox)
        self.history.append(bbox)
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0
    
    def predict(self):
        bbox = self.kf.predict()
        self.time_since_update += 1
        return bbox
    
    def get_state(self):
        return self.kf.statePost[:4]

KalmanBoxTracker.count = 0

class SORT:
    def __init__(self, max_age=30, min_hits=3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.trackers = []
        self.frame_count = 0
    
    def update(self, dets, frame):
        self.frame_count += 1
        
        # Convert detections to [x1, y1, x2, y2]
        if len(dets) > 0:
            dets = dets.cpu().numpy() if hasattr(dets, 'cpu') else dets
            boxes = dets[:, :4]
            scores = dets[:, 4]
            
            # Filter by confidence
            valid_indices = scores > 0.5
            boxes = boxes[valid_indices]
            scores = scores[valid_indices]
        else:
            boxes = np.empty((0, 5))
        
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        ret = []
        matched = []
        u_track = []
        u_detection = []
        matches = {}

        
        for t, trk in enumerate(self.trackers):
            if not np.isnan(trk.get_state()[0]):
                pos = trk.get_state()
                trk_box = np.array([pos[0], pos[1], pos[2], pos[3]])
                trks[t] = np.concatenate((trk_box, [1])).reshape(1, -1)
        
        if len(trks) > 0:
            iou_thresh = 0.3
            matches, u_track, u_detection = self._associate_detections_to_trackers(
                trks, boxes, iou_thresh)
            if u_track is None:
                u_track = []
            if u_detection is None:
                u_detection = []
            if matches is None:
                matches = {}
                
            for t, trk in enumerate(self.trackers):
                if t in matches:
                    d = matches[t]
                    trk.update(boxes[d, :])
                else:
                    trk.predict()
            
            for t, trk in enumerate(self.trackers):
                if t in matches:
                    d = matches[t]
                    trk.update(boxes[d, :])
                else:
                    trk.predict()
        
        for d in u_track:
            trk = self.trackers[d]
            if trk.time_since_update > self.max_age:
                to_del.append(d)
        
        for t in reversed(to_del):
            self.trackers.pop(t)
        
        matched_tracks = []
        for trk_idx, det_idx in matches.items():
            matched_tracks.append(trk_idx)
        
        for d in u_detection:
            trk = KalmanBoxTracker(boxes[d, :])
            self.trackers.append(trk)
        
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id + 1])).reshape(1, -1))
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
        
        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))
    
    def _iou_batch(self, bb_test, bb_gt):
        bb_gt = bb_gt.T
        bb_test = bb_test.T
        xx1 = np.maximum(bb_test[0, :], bb_gt[0, :])
        yy1 = np.maximum(bb_test[1, :], bb_gt[1, :])
        xx2 = np.minimum(bb_test[2, :], bb_gt[2, :])
        yy2 = np.minimum(bb_test[3, :], bb_gt[3, :])
        w = np.maximum(0., xx2 - xx1)
        h = np.maximum(0., yy2 - yy1)
        wh = w * h
        o = wh / ((bb_test[2, :] - bb_test[0, :]) * (bb_test[3, :] - bb_test[1, :])
                  + (bb_gt[2, :] - bb_gt[0, :]) * (bb_gt[3, :] - bb_gt[1, :]) - wh)
        return(o)
    
    def _associate_detections_to_trackers(self, tracks, detections, iou_threshold=0.3):
        if(len(tracks) == 0) or (len(detections) == 0):
            return np.empty((0, 5), dtype=int), np.arange(len(tracks)), np.arange(len(detections))
        
        iou_matrix = self._iou_batch(detections, tracks)
        if min(iou_matrix.shape) > 0:
            a = (iou_matrix > iou_threshold).astype(np.int32)
            if a.sum(1).max() == 1:
                tracked_detections = np.argmax(a, axis=1)
                tracker_indices = np.arange(len(tracks))
                matches = dict(zip(tracker_indices, tracked_detections))
                unmatched_detections = []
                for d, tracked_detection in enumerate(tracked_detections):
                    if tracked_detection not in matches.values():
                        unmatched_detections.append(d)
                unmatched_trackers = []
                for t, trk in enumerate(tracks):
                    if t not in matches.keys():
                        unmatched_trackers.append(t)
                return(matches, np.array(unmatched_trackers), np.array(unmatched_detections))
        matches = {}
        unmatched_trackers, unmatched_detections = [], []
        return(matches, np.array(unmatched_trackers), np.array(unmatched_detections))

def main():
    # Load YOLOv8 model
    model = YOLO('yolov8m.pt')  
    
    # Initialize SORT tracker
    tracker = SORT(max_age=30, min_hits=3)
    
    # Video source (0 for webcam, or path to video file)
    source = 0  # Change to video file path like 'video.mp4'
    
    # Open video capture
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print("Error: Could not open video source")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video FPS: {fps}, Resolution: {width}x{height}")
    
    frame_count = 0
    total_detection_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or failed to read frame")
            break
        
        frame_count += 1
        
        # Start timing for detection
        start_time = time.time()
        
        # YOLO Detection
        results = model(frame, imgsz=640)
        
        # Extract detections
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    # Get bounding box coordinates [x1, y1, x2, y2]
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    class_name = model.names[cls]
                    
                    detections.append([x1, y1, x2, y2, conf])
        
        # Convert to tensor for tracker
        if len(detections) > 0:
            detections = torch.from_numpy(np.array(detections))
            # Update tracker
            tracks = tracker.update(detections, frame)
        else:
            tracks = np.empty((0, 5))
        
        detection_time = time.time() - start_time
        total_detection_time += detection_time
        
        # Draw detections and tracks
        for track in tracks:
            x1, y1, x2, y2, track_id = track
            x1, y1, x2, y2, track_id = int(x1), int(y1), int(x2), int(y2), int(track_id)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw track ID and confidence
            label = f"ID:{track_id}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            # Draw trajectory line (optional)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # FPS calculation
        current_fps = frame_count / total_detection_time if total_detection_time > 0 else 0
        
        # Display FPS and frame info
        cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Frame: {frame_count}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Resize frame for display (optional)
        display_frame = cv2.resize(frame, (1280, 720))
        
        # Show frame
        cv2.imshow('YOLOv8 + SORT Tracking', display_frame)
        
        # Break on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Tracking completed!")

if __name__ == "__main__":
    main()