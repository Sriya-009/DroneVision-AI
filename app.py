import os, tempfile
from pathlib import Path
import pandas as pd
import streamlit as st
from src.pipeline import process_video

st.set_page_config(page_title="DroneVision AI", page_icon="🚁", layout="wide")
st.title("🚁 DroneVision AI")
st.caption("Aerial object detection and environmental understanding")
with st.sidebar:
    st.header("Analysis settings")
    model=st.selectbox("YOLO model",["yolo11n.pt","yolo11s.pt"])
    conf=st.slider("Confidence threshold",0.10,0.90,0.25,0.05)
    seg_fps=st.slider("Segmentation frames per second",1,10,2)
    tracking=st.toggle("Track objects",True)
    do_seg=st.toggle("Environmental segmentation",True)
    seg_model=st.text_input("Segmentation model","nvidia/segformer-b0-finetuned-ade-512-512")
    alpha=st.slider("Segmentation opacity",0.10,0.90,0.45,0.05)
    uploaded=st.file_uploader("Upload drone video",type=["mp4","mov","avi","mkv"])
    go=st.button("▶ Analyze video",type="primary",use_container_width=True,disabled=uploaded is None)
a,b=st.columns([2,1])
with a:
    st.subheader("Original video")
    if uploaded: st.video(uploaded)
    else: st.info("Upload a drone video from the sidebar.")
with b:
    st.subheader("Output")
    st.write("Object detection runs on every source frame. The annotated MP4 keeps original FPS and resolution.")
    st.write("Environmental segmentation is sampled separately to reduce processing time.")
    st.warning("General pretrained models are not guaranteed to recognize every aerial feature. Aerial-specific fine-tuning is needed.")
if go and uploaded:
    out=Path("outputs"); out.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False,suffix=Path(uploaded.name).suffix or ".mp4") as f:
        f.write(uploaded.getbuffer()); source=f.name
    prog=st.progress(0,text="Starting...")
    def cb(done,total,msg): prog.progress(min(done/max(total,1),1.0),text=msg)
    try:
        r=process_video(source,str(out/"annotated_video.mp4"),str(out/"environment_segmentation.mp4"),str(out/"detections.csv"),str(out/"object_summary.csv"),str(out/"environment_summary.csv"),model,conf,seg_fps,tracking,do_seg,seg_model.strip(),alpha,cb)
        st.success("Analysis complete.")
        st.subheader("🎯 Annotated video — boxes, class labels, confidence and tracking IDs")
        st.video(str(out/"annotated_video.mp4"))
        st.caption(f"Full-frame output · {r['source_fps']:.2f} FPS · {r['frames']} frames")
        if do_seg and r["segmentation_frames"]:
            st.subheader("🌍 Environmental segmentation")
            st.video(str(out/"environment_segmentation.mp4"))
            st.caption(f"Segmentation output sampled at approximately {r['segmentation_fps']:.2f} FPS.")
        m=st.columns(4); m[0].metric("Frames processed",r["frames"]); m[1].metric("Detection records",r["detections"]); m[2].metric("Observed track IDs",r["unique_tracks"] if tracking else "—"); m[3].metric("Object categories",r["object_categories"])
        st.subheader("Object summary")
        odf=pd.read_csv(out/"object_summary.csv"); st.dataframe(odf,use_container_width=True,hide_index=True)
        if not odf.empty: st.bar_chart(odf.set_index("object")["detections"])
        if do_seg:
            st.subheader("Environmental feature summary")
            edf=pd.read_csv(out/"environment_summary.csv"); st.dataframe(edf,use_container_width=True,hide_index=True)
            if not edf.empty: st.bar_chart(edf.set_index("feature")["average_pixel_percent"])
        with st.expander("Frame-by-frame detections"): st.dataframe(pd.read_csv(out/"detections.csv"),use_container_width=True,hide_index=True)
        st.subheader("Download results")
        x,y,z=st.columns(3)
        with open(out/"annotated_video.mp4","rb") as f: x.download_button("⬇ Annotated detection video",f,"annotated_video.mp4","video/mp4",use_container_width=True)
        with open(out/"detections.csv","rb") as f: y.download_button("⬇ Detection CSV",f,"detections.csv","text/csv",use_container_width=True)
        with open(out/"object_summary.csv","rb") as f: z.download_button("⬇ Object summary CSV",f,"object_summary.csv","text/csv",use_container_width=True)
        if do_seg:
            x,y=st.columns(2)
            with open(out/"environment_segmentation.mp4","rb") as f: x.download_button("⬇ Segmentation video",f,"environment_segmentation.mp4","video/mp4",use_container_width=True)
            with open(out/"environment_summary.csv","rb") as f: y.download_button("⬇ Environment CSV",f,"environment_summary.csv","text/csv",use_container_width=True)
        st.info("The downloaded annotated MP4 contains the video image with detection overlays. It does not include the webpage/sidebar layout.")
        st.caption("Detection records count repeated sightings; track IDs can switch after occlusion. Segmentation percentages are image-pixel estimates, not surveyed land area.")
    except Exception as e: st.error(f"Analysis failed: {e}")
    finally:
        try: os.remove(source)
        except OSError: pass
