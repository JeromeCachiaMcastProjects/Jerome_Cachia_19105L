#!/usr/bin/env python3

import os, cv2, json, numpy as np, base64, requests
from collections import defaultdict, deque
from ultralytics import YOLO

# ──────────────────────────────────────────────────────────────────────────────
VEHICLE_CLASSES = {"bus", "car", "motorcycle", "truck"}

CONF_THRES = 0.60
IOU_THRES  = 0.45
IMG_SIZE   = 1080

VEHICLE_BOX_BOTTOM_TRIM = 0.05

# ── ROI ───────────────────────────────────────────────────────────────────────
ROI_SCALE_W         = 1.80
ROI_SCALE_H         = 1.60
ROI_DOWN_BIAS       = 0.40
LOWER_PORTION_START = 0.10

# ── Ghost ─────────────────────────────────────────────────────────────────────
GHOST_FRAMES = 25

# ── Mode switching ────────────────────────────────────────────────────────────
MOTION_WINDOW_FRAMES     = 15
MOVING_AREA_SHRINK_RATIO = 0.06
MOVING_CENTER_PX_TOTAL   = 3
MODE_HOLD_FRAMES         = 20
SMALL_BOX_MOVING_AREA    = 10000

# ── Sparse LK ─────────────────────────────────────────────────────────────────
LK_WIN_SIZE  = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA  = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)

ST_MAX_CORNERS = 400
ST_QUALITY     = 0.01
ST_MIN_DIST    = 8
ST_BLOCK_SIZE  = 7

RESEED_POINT_THRESHOLD      = 80
MIN_BG_POINTS_FOR_CONSENSUS = 6

MOVING_MIN_DOWNWARD_FLOW = 0.5
FLOW_ANOMALY_MIN_MOVING  = 2.5
FLOW_ANOMALY_SCALE       = 0.35
FLOW_ANOMALY_MIN_STATIC  = 1.0

MIN_ANOMALY_PTS_MOVING = 1
MIN_ANOMALY_PTS_STATIC = 2
CLUSTER_RADIUS         = 50
CLUSTER_PAD            = 8
MOVING_POINT_BOX_PAD   = 8

GROUND_STRIP_FRACTION = 0.35

# ── Dense Farneback ───────────────────────────────────────────────────────────
FB_PYR_SCALE  = 0.5
FB_LEVELS     = 3
FB_WINSIZE    = 15
FB_ITERATIONS = 3
FB_POLY_N     = 5
FB_POLY_SIGMA = 1.2

# ── Blob geometry ─────────────────────────────────────────────────────────────
MIN_BLOB_AREA_STATIC = 200
MAX_BLOB_AREA_STATIC = 80000
MIN_BLOB_AREA_MOVING = 100
MAX_BLOB_AREA_MOVING = 40000

# ── State machine ─────────────────────────────────────────────────────────────
MIN_DOWNWARD_STEP          = -8
MAX_HORIZONTAL_SHIFT       = 80
MAX_BLOB_MATCH_DIST_FACTOR = 4.0
NEAR_VEHICLE_RADIUS_FACTOR = 4.0

ANOMALY_CONFIRM_FRAMES_MOVING = 1
ANOMALY_CONFIRM_FRAMES_STATIC = 5

DEBUG_PROMOTION_GATE          = True
DEBUG_PROMOTION_EVERY_N_FRAMES = 1

# ── Event ─────────────────────────────────────────────────────────────────────
FRAME_BUFFER_SIZE     = 5
POST_EVENT_FRAMES     = 4
EVENT_COOLDOWN_FRAMES = 30

# ── Ollama ────────────────────────────────────────────────────────────────────
OLLAMA_URL            = "http://localhost:11434/api/chat"
OLLAMA_MODEL          = "qwen3.5:9b"
OLLAMA_IMAGE_SOURCE   = "crops"
OLLAMA_MAX_IMAGES     = 10
OLLAMA_MAX_IMAGE_SIDE = 768
OLLAMA_JPEG_QUALITY   = 85


# ──────────────────────────────────────────────────────────────────────────────
# State containers
# ──────────────────────────────────────────────────────────────────────────────
class VehicleState:
    def __init__(self):
        self.hit_count           = 0
        self.last_blob_box       = None
        self.event_cooldown      = 0
        self.box_center_history  = deque(maxlen=MOTION_WINDOW_FRAMES)
        self.mode_hold_remaining = 0
        self.current_mode        = "static"
        self._last_area_shrink   = 0.0
        self._last_centre_disp   = 0.0
        self.ghost_frames_left   = 0
        self.ghost_roi_box       = None
        self.ghost_vehicle_box   = None
        self.ghost_raw_box       = None

    def update_mode(self, curr_box_center, curr_box_area):
        self.box_center_history.append((curr_box_center, curr_box_area))

        if len(self.box_center_history) >= 2:
            oldest_center, oldest_area = self.box_center_history[0]
            newest_center, newest_area = self.box_center_history[-1]
            area_shrink = (oldest_area - newest_area) / float(oldest_area) \
                          if oldest_area > 0 else 0.0
            centre_disp = np.hypot(newest_center[0] - oldest_center[0],
                                   newest_center[1] - oldest_center[1])
        else:
            area_shrink = 0.0
            centre_disp = 0.0

        is_moving = (area_shrink >= MOVING_AREA_SHRINK_RATIO and
                     centre_disp >= MOVING_CENTER_PX_TOTAL)

        if SMALL_BOX_MOVING_AREA > 0 and curr_box_area < SMALL_BOX_MOVING_AREA:
            is_moving = True

        if is_moving:
            self.mode_hold_remaining = MODE_HOLD_FRAMES
            self.current_mode        = "moving"
        elif self.mode_hold_remaining > 0:
            self.mode_hold_remaining -= 1
            self.current_mode = "moving"
        else:
            self.current_mode = "static"

        self._last_area_shrink = area_shrink
        self._last_centre_disp = centre_disp
        return self.current_mode

    def store_geometry(self, roi_box, trimmed_vbox, raw_vbox):
        self.ghost_roi_box     = roi_box
        self.ghost_vehicle_box = trimmed_vbox
        self.ghost_raw_box     = raw_vbox

    def activate_ghost(self):
        self.ghost_frames_left = GHOST_FRAMES

    def tick_ghost(self):
        if self.ghost_frames_left > 0:
            self.ghost_frames_left -= 1

    @property
    def is_ghost(self):
        return self.ghost_frames_left > 0


class PendingEvent:
    def __init__(self, event_id, trigger_frame_idx, trigger_time_sec,
                 track_id, class_name, vehicle_box, anomaly_box,
                 pre_raw_frames, pre_annotated_frames,
                 trigger_raw_frame, trigger_annotated_frame):
        self.event_id                = event_id
        self.trigger_frame_idx       = trigger_frame_idx
        self.trigger_time_sec        = trigger_time_sec
        self.track_id                = track_id
        self.class_name              = class_name
        self.vehicle_box             = list(map(int, vehicle_box))
        self.anomaly_box             = list(map(int, anomaly_box))
        self.pre_raw_frames          = [f.copy() for f in pre_raw_frames]
        self.pre_annotated_frames    = [f.copy() for f in pre_annotated_frames]
        self.trigger_raw_frame       = trigger_raw_frame.copy()
        self.trigger_annotated_frame = trigger_annotated_frame.copy()
        self.post_raw_frames         = []
        self.post_annotated_frames   = []
        self.done                    = False

    def add_post_frame(self, raw_frame, annotated_frame):
        if len(self.post_raw_frames) < POST_EVENT_FRAMES:
            self.post_raw_frames.append(raw_frame.copy())
            self.post_annotated_frames.append(annotated_frame.copy())
        if len(self.post_raw_frames) >= POST_EVENT_FRAMES:
            self.done = True


# ──────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────────────────────
def iou(a, b):
    xA=max(a[0],b[0]); yA=max(a[1],b[1]); xB=min(a[2],b[2]); yB=min(a[3],b[3])
    inter=max(0,xB-xA)*max(0,yB-yA)
    if inter<=0: return 0.0
    return inter/float(max(1,(a[2]-a[0])*(a[3]-a[1]))+max(1,(b[2]-b[0])*(b[3]-b[1]))-inter)

def intersection_area(a, b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def overlap_ratio(inner, outer):
    return intersection_area(inner,outer)/max(1,(inner[2]-inner[0])*(inner[3]-inner[1]))

def center(box):
    return ((box[0]+box[2])/2.0, (box[1]+box[3])/2.0)

def distance(p1, p2):
    return np.hypot(p1[0]-p2[0], p1[1]-p2[1])

def pt_in_box(px, py, box):
    return box[0]<=px<=box[2] and box[1]<=py<=box[3]

def trim_vehicle_box_bottom(box):
    x1,y1,x2,y2=box; bh=y2-y1
    return [x1,y1,x2,max(y1+1,int(y2-bh*VEHICLE_BOX_BOTTOM_TRIM))]

def expand_box(box, frame_shape):
    h,w=frame_shape[:2]; x1,y1,x2,y2=box
    bw=x2-x1; bh=y2-y1
    cx=(x1+x2)/2.0; cy=(y1+y2)/2.0+ROI_DOWN_BIAS*bh
    return [int(max(0,cx-bw*ROI_SCALE_W/2)), int(max(0,cy-bh*ROI_SCALE_H/2)),
            int(min(w,cx+bw*ROI_SCALE_W/2)), int(min(h,cy+bh*ROI_SCALE_H/2))]

def lower_region(box):
    x1,y1,x2,y2=box
    return [x1, int(y1+LOWER_PORTION_START*(y2-y1)), x2, y2]

def ground_masked_roi(roi_box):
    x1,y1,x2,y2 = roi_box
    roi_h = y2-y1
    masked_y2 = int(y2 - roi_h*GROUND_STRIP_FRACTION)
    return [x1, y1, x2, max(y1+1, masked_y2)]

def overlaps_any_vehicle(blob_box, vehicle_boxes, thresh=0.25):
    return any(iou(blob_box,vb)>thresh for vb in vehicle_boxes)

def near_vehicle_bottom(blob_box, trimmed_vbox, roi_box=None):
    bx, by = center(blob_box)
    if roi_box is not None:
        return pt_in_box(bx, by, roi_box)
    vx=(trimmed_vbox[0]+trimmed_vbox[2])/2.0; vy=trimmed_vbox[3]
    vh=max(1.0,trimmed_vbox[3]-trimmed_vbox[1])
    return np.hypot(bx-vx,by-vy) < NEAR_VEHICLE_RADIUS_FACTOR*vh

def reset_blob_state(state):
    state.hit_count=0; state.last_blob_box=None

def draw_box(img, box, label, color=(0,255,0), thickness=2):
    x1,y1,x2,y2=map(int,box)
    cv2.rectangle(img,(x1,y1),(x2,y2),color,thickness)
    cv2.putText(img,label,(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,0.55,color,2)

def draw_dashed_box(img, box, color=(180,100,255)):
    x1,y1,x2,y2=map(int,box); dash=12
    for x in range(x1,x2,dash*2):
        cv2.line(img,(x,y1),(min(x+dash,x2),y1),color,1)
        cv2.line(img,(x,y2),(min(x+dash,x2),y2),color,1)
    for y in range(y1,y2,dash*2):
        cv2.line(img,(x1,y),(x1,min(y+dash,y2)),color,1)
        cv2.line(img,(x2,y),(x2,min(y+dash,y2)),color,1)


# ──────────────────────────────────────────────────────────────────────────────
# Sparse LK
# ──────────────────────────────────────────────────────────────────────────────
def sample_feature_points(gray):
    return cv2.goodFeaturesToTrack(
        gray, maxCorners=ST_MAX_CORNERS, qualityLevel=ST_QUALITY,
        minDistance=ST_MIN_DIST, blockSize=ST_BLOCK_SIZE)

def compute_background_flow(prev_gray, curr_gray, prev_pts, all_vehicle_boxes):
    if prev_pts is None or len(prev_pts)==0:
        return None, None, (0.0,0.0)
    curr_pts,status,_ = cv2.calcOpticalFlowPyrLK(
        prev_gray,curr_gray,prev_pts,None,
        winSize=LK_WIN_SIZE,maxLevel=LK_MAX_LEVEL,criteria=LK_CRITERIA)
    if curr_pts is None:
        return None,None,(0.0,0.0)
    status=status.ravel()
    good_prev=prev_pts[status==1].reshape(-1,2)
    good_curr=curr_pts[status==1].reshape(-1,2)
    if len(good_prev)==0:
        return good_prev,good_curr,(0.0,0.0)
    bg_mask=np.ones(len(good_prev),dtype=bool)
    for vb in all_vehicle_boxes:
        for i,(px,py) in enumerate(good_prev):
            if pt_in_box(px,py,vb): bg_mask[i]=False
    vecs=(good_curr-good_prev)[bg_mask]
    if len(vecs)<MIN_BG_POINTS_FOR_CONSENSUS:
        vecs=good_curr-good_prev
    bg_flow=(float(np.median(vecs[:,0])),float(np.median(vecs[:,1])))
    return good_prev,good_curr,bg_flow

def adaptive_threshold(bg_flow, moving_mode=False):
    base = FLOW_ANOMALY_MIN_MOVING if moving_mode else FLOW_ANOMALY_MIN_STATIC
    return max(base, np.hypot(bg_flow[0],bg_flow[1])*FLOW_ANOMALY_SCALE)


# ──────────────────────────────────────────────────────────────────────────────
# Moving mode detection
# ──────────────────────────────────────────────────────────────────────────────
def find_anomalous_points_moving(good_prev, good_curr, bg_flow,
                                 roi_box, all_vehicle_boxes):
    if good_prev is None or len(good_prev)==0:
        return []

    threshold  = adaptive_threshold(bg_flow, moving_mode=True)
    bdx, bdy   = bg_flow
    active_roi = ground_masked_roi(roi_box)
    anomalous  = []

    for (px,py),(cx,cy) in zip(good_prev,good_curr):
        if not pt_in_box(px,py,active_roi): continue
        if any(pt_in_box(px,py,vb) for vb in all_vehicle_boxes): continue
        rdx=(cx-px)-bdx; rdy=(cy-py)-bdy
        if np.hypot(rdx,rdy)<threshold: continue
        if rdy < MOVING_MIN_DOWNWARD_FLOW: continue
        anomalous.append((float(px),float(py),rdx,rdy))

    return anomalous

def cluster_points(anomalous_pts, min_pts, min_area, max_area):
    if len(anomalous_pts)<min_pts: return []
    assigned=[-1]*len(anomalous_pts); cid=0
    for i,(xi,yi,*_) in enumerate(anomalous_pts):
        if assigned[i]>=0: continue
        assigned[i]=cid
        for j,(xj,yj,*_) in enumerate(anomalous_pts):
            if assigned[j]>=0: continue
            if np.hypot(xi-xj,yi-yj)<=CLUSTER_RADIUS: assigned[j]=cid
        cid+=1
    boxes=[]
    for c in range(cid):
        members=[anomalous_pts[i] for i,a in enumerate(assigned) if a==c]
        if len(members)<min_pts: continue
        xs=[m[0] for m in members]; ys=[m[1] for m in members]
        x1=int(min(xs))-CLUSTER_PAD; y1=int(min(ys))-CLUSTER_PAD
        x2=int(max(xs))+CLUSTER_PAD; y2=int(max(ys))+CLUSTER_PAD
        area=max(0,x2-x1)*max(0,y2-y1)
        if min_area<=area<=max_area: boxes.append([x1,y1,x2,y2])
    return boxes

def point_boxes(anomalous_pts, roi_box, pad=MOVING_POINT_BOX_PAD):
    rx1,ry1,rx2,ry2 = roi_box
    boxes=[]
    for px,py,*_ in anomalous_pts:
        x1=max(rx1,int(px)-pad); y1=max(ry1,int(py)-pad)
        x2=min(rx2,int(px)+pad); y2=min(ry2,int(py)+pad)
        if x2>x1 and y2>y1:
            boxes.append([x1,y1,x2,y2])
    return boxes


# ──────────────────────────────────────────────────────────────────────────────
# Static mode detection
# ──────────────────────────────────────────────────────────────────────────────
def detect_dense_blobs(prev_gray, curr_gray, bg_flow, roi_box,
                       all_vehicle_boxes, vis=None):
    rx1,ry1,rx2,ry2=roi_box
    if rx2<=rx1 or ry2<=ry1: return []
    prev_crop=prev_gray[ry1:ry2,rx1:rx2]
    curr_crop=curr_gray[ry1:ry2,rx1:rx2]
    if prev_crop.size==0 or curr_crop.size==0: return []

    flow=cv2.calcOpticalFlowFarneback(
        prev_crop,curr_crop,None,
        FB_PYR_SCALE,FB_LEVELS,FB_WINSIZE,
        FB_ITERATIONS,FB_POLY_N,FB_POLY_SIGMA,0)

    threshold=adaptive_threshold(bg_flow, moving_mode=False)
    bdx,bdy=bg_flow
    res_mag=np.sqrt((flow[:,:,0]-bdx)**2+(flow[:,:,1]-bdy)**2)
    mask=(res_mag>=threshold).astype(np.uint8)*255

    for vb in all_vehicle_boxes:
        pad_x = int((vb[2]-vb[0]) * 0.08)
        pad_y = int((vb[3]-vb[1]) * 0.08)
        vx1=max(0, vb[0]-rx1 - pad_x); vy1=max(0, vb[1]-ry1 - pad_y)
        vx2=min(rx2-rx1, vb[2]-rx1 + pad_x); vy2=min(ry2-ry1, vb[3]-ry1 + pad_y)
        if vx2>vx1 and vy2>vy1: mask[vy1:vy2,vx1:vx2]=0

    k5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    k9=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,k5)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,k9)

    if vis is not None:
        ov=np.zeros_like(vis[ry1:ry2,rx1:rx2])
        ov[mask>0]=(0,255,180)
        cv2.addWeighted(vis[ry1:ry2,rx1:rx2],1.0,ov,0.35,0,vis[ry1:ry2,rx1:rx2])

    n,_,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    boxes=[]
    for lid in range(1,n):
        bx1=rx1+stats[lid,cv2.CC_STAT_LEFT]; by1=ry1+stats[lid,cv2.CC_STAT_TOP]
        bx2=bx1+stats[lid,cv2.CC_STAT_WIDTH]; by2=by1+stats[lid,cv2.CC_STAT_HEIGHT]
        area=max(0,bx2-bx1)*max(0,by2-by1)
        if MIN_BLOB_AREA_STATIC<=area<=MAX_BLOB_AREA_STATIC:
            boxes.append([bx1,by1,bx2,by2])
    return boxes

def draw_lk_confirmation_arrows(vis, good_prev, good_curr, bg_flow, blob_box):
    if good_prev is None or blob_box is None: return
    threshold=adaptive_threshold(bg_flow, moving_mode=False)
    bdx,bdy=bg_flow
    for (px,py),(cx,cy) in zip(good_prev,good_curr):
        if not pt_in_box(px,py,blob_box): continue
        rdx=(cx-px)-bdx; rdy=(cy-py)-bdy
        colour=(0,255,255) if np.hypot(rdx,rdy)>=threshold else (120,120,120)
        cv2.arrowedLine(vis,(int(px),int(py)),
                        (int(px+rdx*4),int(py+rdy*4)),colour,1,tipLength=0.4)


# ──────────────────────────────────────────────────────────────────────────────
# Blob picker & state machine helpers
# ──────────────────────────────────────────────────────────────────────────────
def pick_best_blob(blob_boxes, trimmed_vbox, all_vehicle_boxes, roi_box=None,
                   return_debug=False):
    best=None; best_score=-float("inf")
    debug={"input":len(blob_boxes),"vehicle_overlap":0,
           "outside_roi_or_near_gate":0,"accepted":0}
    for bb in blob_boxes:
        if overlaps_any_vehicle(bb,all_vehicle_boxes):
            debug["vehicle_overlap"]+=1
            continue
        if not near_vehicle_bottom(bb, trimmed_vbox, roi_box):
            debug["outside_roi_or_near_gate"]+=1
            continue
        debug["accepted"]+=1
        bx,by=center(bb)
        vx=(trimmed_vbox[0]+trimmed_vbox[2])/2.0; vy=trimmed_vbox[3]
        score=-np.hypot(bx-vx,by-vy)
        if score>best_score: best_score=score; best=bb
    if return_debug:
        debug["best_blob"] = best
        return best, debug
    return best

def moving_downward(blob_box, prev_blob_box):
    if prev_blob_box is None: return False
    _,py=center(prev_blob_box); _,cy=center(blob_box)
    px,_=center(prev_blob_box); cx,_=center(blob_box)
    dy=cy-py; dx=cx-px
    return dy>=MIN_DOWNWARD_STEP and abs(dx)<=max(MAX_HORIZONTAL_SHIFT,abs(dy))

def same_blob_track(blob_box, prev_blob_box, trimmed_vbox):
    if prev_blob_box is None: return False
    vh=max(1.0,trimmed_vbox[3]-trimmed_vbox[1])
    return distance(center(blob_box),center(prev_blob_box))<=MAX_BLOB_MATCH_DIST_FACTOR*vh


# ──────────────────────────────────────────────────────────────────────────────
# Video / IO helpers
# ──────────────────────────────────────────────────────────────────────────────
def get_video_info(path):
    cap=cv2.VideoCapture(path)
    if not cap.isOpened(): return None
    info={"total_frames":int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
          "fps":cap.get(cv2.CAP_PROP_FPS),
          "width":int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
          "height":int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    info["duration"]=info["total_frames"]/info["fps"] if info["fps"] else 0.0
    cap.release(); return info

def save_video(frames, out_path, fps, width, height):
    if not frames: return False
    fourcc=cv2.VideoWriter_fourcc(*"mp4v")
    writer=cv2.VideoWriter(out_path,fourcc,fps or 30.0,(width,height))
    if not writer.isOpened(): return False
    for f in frames:
        if f.shape[1]!=width or f.shape[0]!=height: f=cv2.resize(f,(width,height))
        writer.write(f)
    writer.release(); return True

def image_to_base64(path):
    img=cv2.imread(path)
    if img is None:
        with open(path,"rb") as f: return base64.b64encode(f.read()).decode()
    h,w=img.shape[:2]
    if max(h,w)>OLLAMA_MAX_IMAGE_SIDE:
        scale=OLLAMA_MAX_IMAGE_SIDE/float(max(h,w))
        img=cv2.resize(img,(max(1,int(w*scale)),max(1,int(h*scale))),
                       interpolation=cv2.INTER_AREA)
    ok,enc=cv2.imencode(".jpg",img,[int(cv2.IMWRITE_JPEG_QUALITY),OLLAMA_JPEG_QUALITY])
    if not ok: raise RuntimeError(f"Cannot encode {path}")
    return base64.b64encode(enc.tobytes()).decode()


# ──────────────────────────────────────────────────────────────────────────────
# Event finalisation
# ──────────────────────────────────────────────────────────────────────────────
def finalize_event(event, events_root, fps, width, height):
    folder=os.path.join(events_root,f"event_{event.event_id:04d}")
    os.makedirs(folder,exist_ok=True)
    cv2.imwrite(os.path.join(folder,"trigger_raw.jpg"),event.trigger_raw_frame)
    cv2.imwrite(os.path.join(folder,"trigger_annotated.jpg"),event.trigger_annotated_frame)

    raw_f=event.pre_raw_frames+[event.trigger_raw_frame]+event.post_raw_frames
    ann_f=event.pre_annotated_frames+[event.trigger_annotated_frame]+event.post_annotated_frames
    save_video(raw_f,os.path.join(folder,"event_raw.mp4"),fps,width,height)
    save_video(ann_f,os.path.join(folder,"event_annotated.mp4"),fps,width,height)

    for sub in ("frames","crops","keyframes"):
        os.makedirs(os.path.join(folder,sub),exist_ok=True)

    vx1,vy1,vx2,vy2=event.vehicle_box
    pw=int((vx2-vx1)*0.5); ph=int((vy2-vy1)*0.5)
    total=len(raw_f)
    for idx,frm in enumerate(raw_f):
        cv2.imwrite(os.path.join(folder,"frames",f"frame_{idx:03d}.jpg"),frm)
        fh,fw=frm.shape[:2]
        crop=frm[max(0,vy1-ph):min(fh,vy2+ph),max(0,vx1-pw):min(fw,vx2+pw)]
        if crop.size>0:
            cv2.imwrite(os.path.join(folder,"crops",f"crop_{idx:03d}.jpg"),crop)
    if total>0:
        for i,idx in enumerate(sorted(set([0,max(0,len(event.pre_raw_frames)-1),
                len(event.pre_raw_frames),min(total-1,len(event.pre_raw_frames)+10),total-1]))):
            cv2.imwrite(os.path.join(folder,"keyframes",
                                     f"keyframe_{i:02d}_idx_{idx:03d}.jpg"),raw_f[idx])

    metadata={"event_id":event.event_id,"trigger_frame_idx":event.trigger_frame_idx,
               "trigger_time_sec":event.trigger_time_sec,"source_track_id":event.track_id,
               "source_vehicle_class":event.class_name,"vehicle_box_xyxy":event.vehicle_box,
               "anomaly_box_xyxy":event.anomaly_box,"pre_event_frames":len(event.pre_raw_frames),
               "post_event_frames":len(event.post_raw_frames),
               "total_frames_in_event_package":total,
               "raw_video_file":"event_raw.mp4","annotated_video_file":"event_annotated.mp4",
               "ollama_prompt_suggestion":(
                   "These frames show a possible road anomaly near a moving vehicle. "
                   "Describe what appears to fall or spill from the vehicle, if anything. "
                   "State whether it looks more like solid debris, liquid, spray, shadow, "
                   "or a false positive.")}
    with open(os.path.join(folder,"metadata.json"),"w") as f: json.dump(metadata,f,indent=2)

    try:
        result=analyze_event_with_ollama(folder)
        with open(os.path.join(folder,"vision_analysis.json"),"w") as f:
            json.dump(result,f,indent=2)
        print(f"[VISION] Saved analysis for event {event.event_id}")
    except Exception as e:
        print(f"[VISION ERROR] Event {event.event_id}: {e}")
    print(f"[EVENT] Finalized: {folder}")

def analyze_event_with_ollama(folder, model_name=OLLAMA_MODEL):
    image_dir=os.path.join(folder,OLLAMA_IMAGE_SOURCE)
    if not os.path.isdir(image_dir): image_dir=os.path.join(folder,"frames")
    image_files=sorted(os.path.join(image_dir,n) for n in os.listdir(image_dir)
                       if n.lower().endswith((".jpg",".jpeg",".png")))[:OLLAMA_MAX_IMAGES]
    if not image_files: raise RuntimeError(f"No images in {image_dir}")
    prompt="""You are analyzing a short sequence of road-scene frames from a possible vehicle-related anomaly.
The frames are ordered chronologically.
Return JSON only:
{"anomaly_present":true or false,"anomaly_description":"...","hazard_level":1/2/3,"hazard_reason":"..."}
Hazard: 1=low(water,bottle), 2=medium(bags,branches), 3=high(furniture,oil,major obstruction)"""
    payload={"model":model_name,
              "messages":[{"role":"user","content":prompt,
                           "images":[image_to_base64(p) for p in image_files]}],
              "stream":False,"options":{"temperature":0.1}}
    r=requests.post(OLLAMA_URL,json=payload,timeout=120)
    if not r.ok: raise RuntimeError(f"Ollama {r.status_code}: {r.text[:500]}")
    data=r.json()
    return {"model":model_name,"image_source":os.path.basename(image_dir),
            "image_files":[os.path.basename(p) for p in image_files],
            "response":data["message"]["content"]}


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────
def main():
    project_root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path  =os.path.join(project_root,"results","runs","train2","weights","best.pt")
    source_video=os.path.join(project_root,"data","raw_videos","clip_11.mp4")
    output_dir  =os.path.join(project_root,"results","outputs","v22_c11")

    print("[INFO] anomaly_detection_v22.py")
    print(f"[INFO] Model:  {model_path}")
    print(f"[INFO] Video:  {source_video}")
    print(f"[INFO] Output: {output_dir}")

    if not os.path.exists(model_path): print(f"[ERROR] {model_path}"); return
    if not os.path.exists(source_video): print(f"[ERROR] {source_video}"); return

    vi=get_video_info(source_video)
    if vi is None: print("[ERROR] Cannot open video"); return
    print(f"[INFO] {vi['width']}x{vi['height']} @ {vi['fps']:.1f}fps "
          f"{vi['total_frames']}f {vi['duration']:.1f}s")

    os.makedirs(output_dir,exist_ok=True)
    event_dir=os.path.join(output_dir,"events"); os.makedirs(event_dir,exist_ok=True)
    debug_path=os.path.join(output_dir,"debug_visualization.mp4")
    fps=vi["fps"] or 30.0; width=vi["width"]; height=vi["height"]

    debug_writer=cv2.VideoWriter(debug_path,cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
    if not debug_writer.isOpened(): print(f"[ERROR] {debug_path}"); return

    model=YOLO(model_path); names=model.names
    states: dict[int,VehicleState]=defaultdict(VehicleState)
    prev_active_ids: set[int]=set()
    raw_buf=deque(maxlen=FRAME_BUFFER_SIZE)
    ann_buf=deque(maxlen=FRAME_BUFFER_SIZE)
    pending_events=[]; event_index=0; frame_idx=0
    prev_gray=None; prev_pts=None

    results=model.track(source=source_video,stream=True,imgsz=IMG_SIZE,
                         conf=CONF_THRES,iou=IOU_THRES,half=True,
                         tracker="botsort.yaml",persist=True,
                         verbose=False,show=False,save=False)

    for r in results:
        if frame_idx%10==0:
            total=vi["total_frames"]
            print(f"[INFO] Frame {frame_idx}/{total} ({100*frame_idx/total if total else 0:.1f}%)")

        frame=r.orig_img.copy(); vis=frame.copy()
        curr_gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

        vehicle_tracks=[]; all_vehicle_boxes=[]; curr_active_ids=set()

        if r.boxes is not None and len(r.boxes)>0:
            xyxy=r.boxes.xyxy.cpu().numpy()
            cls_ids=r.boxes.cls.cpu().numpy().astype(int)
            ids=(r.boxes.id.cpu().numpy().astype(int)
                 if r.boxes.id is not None else np.full(len(xyxy),-1))
            for box,cls_id,track_id in zip(xyxy,cls_ids,ids):
                cls_name=names[int(cls_id)]
                if cls_name not in VEHICLE_CLASSES or track_id<0: continue
                raw_box=list(map(int,box.tolist()))
                trimmed=trim_vehicle_box_bottom(raw_box)
                roi_box=lower_region(expand_box(trimmed,frame.shape))
                vehicle_tracks.append({"track_id":int(track_id),"class_name":cls_name,
                                        "raw_box":raw_box,"trimmed":trimmed,"roi_box":roi_box})
                all_vehicle_boxes.append(raw_box)
                curr_active_ids.add(int(track_id))
                draw_box(vis,raw_box,f"{cls_name}:{track_id}",(0,255,0))

        for tid in prev_active_ids-curr_active_ids:
            st=states[tid]
            if st.ghost_roi_box is not None:
                st.activate_ghost()
                print(f"[GHOST] Track {tid} lost — ghost {GHOST_FRAMES}f")

        good_prev,good_curr,bg_flow=compute_background_flow(
            prev_gray,curr_gray,prev_pts,all_vehicle_boxes)

        if prev_gray is not None:
            bdx,bdy=bg_flow
            cv2.arrowedLine(vis,(40,40),(int(40+bdx*3),int(40+bdy*3)),(255,200,0),2,tipLength=0.4)

        slots=[]
        for tr in vehicle_tracks:
            draw_box(vis,tr["roi_box"],f"roi:{tr['track_id']}",(255,255,0))
            slots.append((tr["track_id"],tr["roi_box"],tr["trimmed"],tr["raw_box"],False))
        for tid,st in states.items():
            if tid in curr_active_ids: continue
            if st.is_ghost and st.ghost_roi_box is not None:
                slots.append((tid,st.ghost_roi_box,st.ghost_vehicle_box,st.ghost_raw_box,True))
                draw_dashed_box(vis,st.ghost_roi_box)
                cv2.putText(vis,f"ghost:{tid}({st.ghost_frames_left}f)",
                            (st.ghost_roi_box[0],st.ghost_roi_box[1]-6),
                            cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,100,255),1)

        triggered_events_this_frame=[]

        for (track_id,roi_box,trimmed_vbox,raw_vbox,is_ghost) in slots:
            state=states[track_id]
            if prev_gray is None: continue

            if is_ghost:
                mode = "moving"
            else:
                raw_area = (raw_vbox[2]-raw_vbox[0]) * (raw_vbox[3]-raw_vbox[1])
                mode = state.update_mode(center(raw_vbox), raw_area)

            roi_border_color = (0,200,0) if mode=="static" else (255,0,255)
            shrink_str = f"{getattr(state,'_last_area_shrink',0)*100:.1f}%"
            disp_str   = f"{getattr(state,'_last_centre_disp',0):.1f}px"
            draw_box(vis, roi_box,
                     f"roi:{track_id}[{'S' if mode=='static' else 'M'}]"
                     f" sh={shrink_str} d={disp_str}",
                     roi_border_color)

            anomalous_pt_count = None
            if mode=="static":
                blob_boxes=detect_dense_blobs(
                    prev_gray,curr_gray,bg_flow,roi_box,all_vehicle_boxes,vis=vis)
            else:
                anomalous_pts=find_anomalous_points_moving(
                    good_prev,good_curr,bg_flow,roi_box,all_vehicle_boxes)
                anomalous_pt_count = len(anomalous_pts)
                for (ax,ay,rdx,rdy) in anomalous_pts:
                    cv2.circle(vis,(int(ax),int(ay)),3,(0,255,255),-1)
                    cv2.arrowedLine(vis,(int(ax),int(ay)),
                                    (int(ax+rdx*3),int(ay+rdy*3)),
                                    (0,200,255),1,tipLength=0.4)
                blob_boxes=point_boxes(anomalous_pts, roi_box)
                gx1,gy1,gx2,gy2=ground_masked_roi(roi_box)
                cv2.line(vis,(gx1,gy2),(gx2,gy2),(255,80,80),1)

            best_blob,pick_debug=pick_best_blob(
                blob_boxes,trimmed_vbox,all_vehicle_boxes,roi_box,
                return_debug=True)

            if (DEBUG_PROMOTION_GATE and
                    frame_idx % max(1,DEBUG_PROMOTION_EVERY_N_FRAMES) == 0):
                moving_extra = (f" pts={anomalous_pt_count}"
                                if anomalous_pt_count is not None else "")
                print(f"[GATE] f={frame_idx} track={track_id} "
                      f"mode={mode} ghost={is_ghost}{moving_extra} "
                      f"blobs={pick_debug['input']} "
                      f"reject_vehicle={pick_debug['vehicle_overlap']} "
                      f"reject_roi={pick_debug['outside_roi_or_near_gate']} "
                      f"accepted={pick_debug['accepted']} "
                      f"best={best_blob}")

            confirm_threshold = (ANOMALY_CONFIRM_FRAMES_MOVING if mode == "moving"
                                 else ANOMALY_CONFIRM_FRAMES_STATIC)

            if mode=="static" and best_blob is not None:
                draw_lk_confirmation_arrows(vis,good_prev,good_curr,bg_flow,best_blob)

            if best_blob is not None:
                same_track =same_blob_track(best_blob,state.last_blob_box,trimmed_vbox)
                moving_down=moving_downward(best_blob,state.last_blob_box)

                if state.last_blob_box is None or not same_track:
                    state.hit_count=1; state.last_blob_box=best_blob
                else:
                    if moving_down or mode == "moving":
                        state.hit_count+=1; state.last_blob_box=best_blob
                    else:
                        state.hit_count=max(0,state.hit_count-1)
                        if state.hit_count==0: reset_blob_state(state)

                fill  = min(state.hit_count, confirm_threshold)
                empty = max(0, confirm_threshold - fill)
                bar = (f"[{'█'*fill}{'░'*min(empty,10)}]"
                       if confirm_threshold <= 10
                       else f"[{state.hit_count}/{confirm_threshold}]")
                blob_label=(f"{'G:' if is_ghost else ''}{track_id}"
                            f"[{'S' if mode=='static' else 'M'}]{bar}")
                blob_color=(0,0,255) if state.hit_count>=confirm_threshold else (0,165,255)
                draw_box(vis,best_blob,blob_label,blob_color)

                if state.event_cooldown==0 and state.hit_count>=confirm_threshold:
                    event_index+=1
                    save_vbox=raw_vbox or trimmed_vbox
                    cls_name=("ghost" if is_ghost else
                               next((t["class_name"] for t in vehicle_tracks
                                     if t["track_id"]==track_id),"unknown"))
                    triggered_events_this_frame.append({
                        "event_id":event_index,"track_id":track_id,
                        "class_name":cls_name,"vehicle_box":save_vbox,
                        "anomaly_box":best_blob,"trigger_frame_idx":frame_idx,
                        "trigger_time_sec":frame_idx/fps,
                        "is_ghost_trigger":is_ghost,"detection_mode":mode})
                    print(f"[EVENT] id={event_index} track={track_id} "
                          f"frame={frame_idx} mode={mode} ghost={is_ghost}")
                    state.event_cooldown=EVENT_COOLDOWN_FRAMES
                    reset_blob_state(state)
            else:
                state.hit_count=max(0,state.hit_count-1)
                if state.hit_count==0: reset_blob_state(state)

            if state.event_cooldown>0: state.event_cooldown-=1

            cv2.putText(vis,f"hits:{state.hit_count}/{confirm_threshold} hold:{state.mode_hold_remaining}",
                        (roi_box[0],roi_box[3]+14),
                        cv2.FONT_HERSHEY_SIMPLEX,0.40,(200,200,200),1)

        for tr in vehicle_tracks:
            st=states[tr["track_id"]]
            st.store_geometry(tr["roi_box"],tr["trimmed"],tr["raw_box"])
            st.ghost_frames_left=0
        for tid,st in states.items():
            if tid not in curr_active_ids: st.tick_ghost()
        prev_active_ids=curr_active_ids

        if good_curr is not None and len(good_curr)>=RESEED_POINT_THRESHOLD:
            prev_pts=good_curr.reshape(-1,1,2).astype(np.float32)
        else:
            prev_pts=sample_feature_points(curr_gray)
        prev_gray=curr_gray.copy()

        debug_writer.write(vis)
        raw_buf.append(frame.copy()); ann_buf.append(vis.copy())

        for ev in triggered_events_this_frame:
            pending_events.append(PendingEvent(
                event_id=ev["event_id"],trigger_frame_idx=ev["trigger_frame_idx"],
                trigger_time_sec=ev["trigger_time_sec"],track_id=ev["track_id"],
                class_name=ev["class_name"],vehicle_box=ev["vehicle_box"],
                anomaly_box=ev["anomaly_box"],pre_raw_frames=list(raw_buf),
                pre_annotated_frames=list(ann_buf),trigger_raw_frame=frame,
                trigger_annotated_frame=vis))

        for ev in pending_events: ev.add_post_frame(frame,vis)
        completed=[ev for ev in pending_events if ev.done]
        for ev in completed:
            finalize_event(ev,event_dir,fps,width,height); pending_events.remove(ev)

        cv2.imshow("Debris Detection v22",vis)
        if cv2.waitKey(1)&0xFF==ord("q"): print("[INFO] Interrupted."); break
        frame_idx+=1

    for ev in pending_events: finalize_event(ev,event_dir,fps,width,height)
    debug_writer.release()
    print(f"[INFO] Debug video: {debug_path}")
    cv2.destroyAllWindows()

if __name__=="__main__":
    try: main()
    except Exception as e: print(f"[FATAL] {e}"); raise