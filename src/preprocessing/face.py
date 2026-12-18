"""Offline frame-wise MediaPipe landmarks, EAR/MAR, frozen VGG16 GAP."""
import numpy as np
# Deterministic 68-point subset of Face Mesh. The paper did not enumerate indices.
LANDMARKS=[234,93,132,58,172,136,150,149,152,378,379,365,397,288,361,323,454,
           70,63,105,66,107,336,296,334,293,300,
           168,6,197,195,5,4,98,2,327,
           33,160,158,133,153,144,362,385,387,263,373,380,
           61,40,37,0,267,270,291,321,314,17,84,91,78,81,13,311,308,402,14,178]
assert len(LANDMARKS)==68
def dist(p,q): return float(np.linalg.norm(p-q))
def ear(p,idx):
    a,b,c,d,e,f=p[idx]
    return (dist(b,f)+dist(c,e))/(2*max(dist(a,d),1e-8))
def geometry(p):
    return [(ear(p,[33,160,158,133,153,144])+ear(p,[362,385,387,263,373,380]))/2,
            (dist(p[13],p[14])+dist(p[81],p[178])+dist(p[311],p[402]))/(3*max(dist(p[78],p[308]),1e-8))]
class FaceExtractor:
    def __init__(self,device="cpu"):
        import torch,cv2,mediapipe as mp
        from torchvision.models import vgg16,VGG16_Weights
        from torchvision.transforms import Compose,Resize,ToTensor,Normalize
        from PIL import Image
        self.torch=torch; self.cv2=cv2;self.Image=Image;self.device=device
        self.mesh=mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=1,min_detection_confidence=.5)
        self.vgg=vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval().to(device)
        for p in self.vgg.parameters():p.requires_grad=False
        self.transform=Compose([Resize((224,224)),ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
    def close(self):self.mesh.close()
    def frame(self,frame):
        cv2=self.cv2; rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        faces=self.mesh.process(rgb).multi_face_landmarks
        if not faces:return np.zeros(650,np.float32),False
        p=np.array([(v.x,v.y) for v in faces[0].landmark],dtype=np.float32)
        h,w=rgb.shape[:2]; lo=np.maximum((p.min(0)*[w,h]).astype(int),0);hi=np.minimum(np.ceil(p.max(0)*[w,h]).astype(int),[w,h])
        if np.any(hi-lo<4):return np.zeros(650,np.float32),False
        crop=rgb[lo[1]:hi[1],lo[0]:hi[0]]
        with self.torch.no_grad():
            z=self.vgg(self.transform(self.Image.fromarray(crop)).unsqueeze(0).to(self.device)).mean((2,3)).cpu().numpy()[0]
        return np.concatenate([p[LANDMARKS].ravel(),geometry(p),z]).astype("float32"),True
    def windows(self,path,starts,offset):
        cv2=self.cv2
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():raise FileNotFoundError(f"Unable to open video {path}")
        fps=cap.get(cv2.CAP_PROP_FPS)
        if fps<=0:raise ValueError(f"Video FPS unavailable: {path}")
        out=np.zeros((len(starts),10,650),np.float32);mask=np.zeros((len(starts),10),bool);cache={}
        try:
            for i,t in enumerate(starts):
                for j in range(10):
                    f=round((offset+t+j/5)*fps)
                    if f<0:continue
                    if f not in cache:
                        cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                        ok,frame=cap.read()
                        cache[f]=self.frame(frame) if ok else (np.zeros(650,np.float32),False)
                    out[i,j],mask[i,j]=cache[f]
        finally:cap.release()
        return out,mask

def load_features(path,n):
    with np.load(path,allow_pickle=False) as p:
        x=p["features"].astype("float32");m=p["frame_mask"].astype(bool)
    if x.shape!=(n,10,650) or m.shape!=(n,10) or not np.isfinite(x).all():raise ValueError(f"Invalid offline features: {path}")
    return x,m
