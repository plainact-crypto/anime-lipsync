"""CPU multi-shot renderer. Local assets only; ffmpeg must be on PATH."""
import argparse, json, math, subprocess, tempfile
from pathlib import Path
import cv2
import numpy as np

def ff(*args):
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y",*map(str,args)],check=True)

def render(manifest, output):
    path=Path(manifest).resolve(); p=json.loads(path.read_text(encoding="utf-8")); root=path.parent
    W,H,fps=map(int,[p.get("width",1280),p.get("height",720),p.get("fps",24)])
    if W%2 or H%2 or min(W,H,fps)<=0: raise ValueError("Use positive even dimensions")
    shots=p["shots"]; audio=root/p["audio"]; duration=float(p["duration"])
    if not shots or abs(shots[0]["start"])>1e-6 or abs(shots[-1]["end"]-duration)>1e-5: raise ValueError("Timeline coverage")
    for i,s in enumerate(shots):
        if s["end"]<=s["start"] or (i and abs(s["start"]-shots[i-1]["end"])>1e-5): raise ValueError("Timeline gap or overlap")
        if s.get("kind")!="black" and not (root/s["asset"]).is_file(): raise FileNotFoundError(s["asset"])
    def fit(im):
        h,w=im.shape[:2]; scale=max(W/w,H/h); im=cv2.resize(im,(math.ceil(w*scale),math.ceil(h*scale))); y=(im.shape[0]-H)//2;x=(im.shape[1]-W)//2;return im[y:y+H,x:x+W].copy()
    with tempfile.TemporaryDirectory() as td:
        wav=Path(td)/"audio.raw"; ff("-i",audio,"-f","f32le","-ac","1","-ar","16000",wav)
        pcm=np.fromfile(wav,dtype="<f4"); hop=512
        if len(pcm)/16000+0.1<duration: raise ValueError("Audio shorter than timeline")
        chunks=np.pad(pcm,(0,(-len(pcm))%hop)).reshape(-1,hop)
        energy=np.sqrt(np.mean(chunks**2,axis=1))
        # Optional precomputed speech probabilities, matching 32 ms frames.
        vad=np.load(root/p["vad"]) if p.get("vad") else None
        if vad is not None and (vad.ndim!=1 or len(vad)<len(energy)-1): raise ValueError("Invalid VAD array")
        # Per-shot mouth pins are normalized in fitted output coordinates.
        def mouth(im, pins, amount):
            pts=np.array(pins,np.float32)*[W,H]; n=len(pts)
            R,L=pts[0],pts[n//2]; center=(R+L)/2; d=R-L; w=np.linalg.norm(d)
            if w<3:return im
            u=d/w; normal=np.array([-u[1],u[0]])
            local=(pts-center)@np.stack([u,normal],axis=1)
            pad=w*.85; x0=max(0,int(pts[:,0].min()-pad)); x1=min(W,int(pts[:,0].max()+pad+1)); y0=max(0,int(pts[:,1].min()-pad));y1=min(H,int(pts[:,1].max()+pad+1))
            if x1<=x0 or y1<=y0:return im
            yy,xx=np.mgrid[y0:y1,x0:x1].astype(np.float32); U=(xx-center[0])*u[0]+(yy-center[1])*u[1]; B=(xx-center[0])*normal[0]+(yy-center[1])*normal[1]
            def chain(a):
                a=a[np.argsort(a[:,0])];return np.interp(U,a[:,0],a[:,1])
            a=chain(local[:n//2+1]);b=chain(np.vstack([local[n//2:],local[0]]));hi=np.minimum(a,b);lo=np.maximum(a,b)
            taper=np.maximum(0,1-(2*U/w)**2)**.75; gap=taper*(.5+w*.22*amount); seam=hi+.2*(lo-hi);top=seam-.2*gap;bottom=seam+.8*gap
            def smooth(x): x=np.clip(x,0,1);return x*x*(3-2*x)
            src=np.where(B<top,B+(hi-top)*(1-smooth((top-B)/(w*.5))),np.where(B>bottom,B+(lo-bottom)*(1-smooth((B-bottom)/(w*.5))),hi+(lo-hi)*np.clip((B-top)/np.maximum(gap,.01),0,1)))
            shift=np.where(abs(U)<w/2,src-B,0); mx=(xx+normal[0]*shift).astype(np.float32);my=(yy+normal[1]*shift).astype(np.float32)
            patch=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            if amount>.05:
                alpha=(smooth(np.minimum(B-top,bottom-B)/max(.5,w*.012))*((lo-hi)<max(1.5,w*.035))*(abs(U)<w/2))[...,None]
                patch=np.clip(patch*(1-alpha)+np.array([44,36,57])*alpha,0,255).astype(np.uint8)
            im[y0:y1,x0:x1]=patch;return im
        raw=Path(td)/"silent.mp4"
        proc=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r",str(fps),"-i","-","-an","-c:v","libx264","-preset","veryfast","-crf","19","-pix_fmt","yuv420p",str(raw)],stdin=subprocess.PIPE)
        idx=-1; cap=None; still=None
        try:
            for frame in range(round(duration*fps)):
                t=frame/fps
                j=next((k for k,s in enumerate(shots) if t<s["end"]),len(shots)-1); s=shots[j]
                if j!=idx:
                    if cap:cap.release();cap=None
                    idx=j;print(f"Shot {j+1}/{len(shots)}",flush=True)
                    kind=s.get("kind","image")
                    if kind=="image":
                        still=cv2.imread(str(root/s["asset"])); 
                        if still is None:raise ValueError("Unreadable image")
                        still=fit(still)
                    elif kind=="video":
                        cap=cv2.VideoCapture(str(root/s["asset"]))
                        if not cap.isOpened():raise ValueError("Unreadable video")
                    elif kind!="black":raise ValueError("Unknown shot kind")
                local=t-s["start"]; progress=local/(s["end"]-s["start"])
                if kind=="black": im=np.zeros((H,W,3),np.uint8)
                elif kind=="video":
                    vf=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    target=min(max(0,count-1),int(local*vf));cap.set(cv2.CAP_PROP_POS_FRAMES,target);ok,im=cap.read()
                    if not ok:raise ValueError("Video decode failed")
                    im=fit(im)
                else:
                    im=still.copy()
                    if s.get("mouth"):
                        i=min(len(energy)-1,int(t/.032)); allowed=any(a<=t<b for a,b in s.get("speech",[]))
                        if vad is not None:allowed=allowed and vad[min(i,len(vad)-1)]>=p.get("vad_threshold",.45)
                        amp=float(np.clip((energy[i]-.02)*12,0,1)) if allowed else 0
                        im=mouth(im,s["mouth"],amp)
                camera=s.get("camera","still"); strength=float(s.get("strength",.3)); q=progress*progress*(3-2*progress)
                scale=1+strength*.25*(q if camera=="push" else 1-q if camera=="pull" else (.5+.5*math.sin(local*.6)) if camera=="random" else 0)
                if scale>1:
                    cw,ch=int(W/scale),int(H/scale);x=(W-cw)//2;y=(H-ch)//2;im=cv2.resize(im[y:y+ch,x:x+cw],(W,H))
                if s.get("vignette"):
                    yy,xx=np.ogrid[-1:1:complex(H),-1:1:complex(W)]; im=(im*np.clip(1-.16*(xx*xx+yy*yy),.6,1)[...,None]).astype(np.uint8)
                proc.stdin.write(im.tobytes())
        finally:
            if cap:cap.release()
            proc.stdin.close(); rc=proc.wait()
        if rc:raise RuntimeError("Video encoding failed")
        ff("-i",raw,"-i",audio,"-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","192k","-t",duration,"-movflags","+faststart",output)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("manifest");ap.add_argument("output");args=ap.parse_args();render(args.manifest,args.output)
