import gradio as gr
import cv2
import easyocr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# EasyOCR load karein
reader = easyocr.Reader(['en'], gpu=False)

def process_video_web(video_path, new_text):
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    output_path = "output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        results = reader.readtext(frame)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        
        for (bbox, text, prob) in results:
            (top_left, top_right, bottom_right, bottom_left) = bbox
            top_left = tuple(map(int, top_left))
            bottom_right = tuple(map(int, bottom_right))
            cv2.rectangle(mask, top_left, bottom_right, 255, -1)
            
        if np.any(mask):
            frame = cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
            
            img_pil = Image.fromarray(frame)
            draw = ImageDraw.Draw(img_pil)
            font = ImageFont.load_default()
            for (bbox, text, prob) in results:
                top_left = tuple(map(int, bbox[0]))
                draw.text((top_left[0], top_left[1] - 15), new_text, font=font, fill=(0, 255, 0))
            frame = np.array(img_pil)
            
        out.write(frame)
        
    cap.release()
    out.release()
    return output_path

# Gradio Interface
interface = gr.Interface(
    fn=process_video_web,
    inputs=[gr.Video(label="Video Upload Karein"), gr.Textbox(label="Naya Text")],
    outputs=gr.Video(label="Processed Video"),
    title="Video Text Editor",
    description="Video ka text remove karein aur naya text lagayein."
)

interface.launch()
