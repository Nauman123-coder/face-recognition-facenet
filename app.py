import streamlit as st
from keras_facenet import FaceNet
from mtcnn import MTCNN
import numpy as np
from PIL import Image
import cv2
import pickle
import os
import io

# Load model and detector
@st.cache_resource
def load_model():
    embedder = FaceNet()
    return embedder, embedder.model, MTCNN()

embedder, model, detector = load_model()

# Database file (persistent across runs)
DB_FILE = 'face_database.pkl'

# Load or initialize database
def load_database():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, 'rb') as f:
            return pickle.load(f)
    return {}  # {name: embedding}

def save_database(database):
    with open(DB_FILE, 'wb') as f:
        pickle.dump(database, f)

database = load_database()

# Sidebar for adding to database
st.sidebar.title("Add to Database")
name = st.sidebar.text_input("Enter Name")
uploaded_face = st.sidebar.file_uploader("Upload Face Image", type=["jpg", "png", "jpeg"])

if st.sidebar.button("Add Person") and name and uploaded_face:
    try:
        img = Image.open(uploaded_face).convert('RGB').resize((160, 160))
        img_array = np.array(img)
        embedding = embedder.embeddings([img_array])[0]
        database[name] = embedding
        save_database(database)
        st.sidebar.success(f"{name} added to database!")
    except Exception as e:
        st.sidebar.error(f"Error adding {name}: {e}")

# Main app
st.title("Face Recognition App")
st.write("Verify a face using webcam or uploaded image. Database is saved locally.")

# Tabs for modes
tab1, tab2 = st.tabs(["Webcam Verification", "Upload Image Verification"])

with tab1:
    st.subheader("Live Webcam Verification")
    camera_img = st.camera_input("Take a photo from webcam")
    if camera_img:
        img = Image.open(camera_img).convert('RGB').resize((160, 160))
        img_array = np.array(img)
        
        # Detect face (for cropping if needed)
        faces = detector.detect_faces(img_array)
        if faces:
            # Use first detected face
            x, y, w, h = faces[0]['box']
            face_crop = img_array[y:y+h, x:x+w]
            face_crop = cv2.resize(face_crop, (160, 160))
            embedding = embedder.embeddings([face_crop])[0]
            
            # Verify
            min_dist = float('inf')
            identity = 'Unknown'
            threshold = 0.9  # Adjustable
            for db_name, db_emb in database.items():
                dist = np.linalg.norm(embedding - db_emb)
                if dist < min_dist:
                    min_dist = dist
                    identity = db_name
            
            if min_dist < threshold:
                st.success(f"Match: {identity} (distance: {min_dist:.2f})")
            else:
                st.warning(f"No match (closest: {identity} at {min_dist:.2f})")
            
            # Show image
            st.image(img, caption="Captured Image")
        else:
            st.error("No face detected!")

with tab2:
    st.subheader("Upload Image for Verification")
    uploaded_verify = st.file_uploader("Upload Image to Verify", type=["jpg", "png", "jpeg"])
    if uploaded_verify:
        img = Image.open(uploaded_verify).convert('RGB').resize((160, 160))
        img_array = np.array(img)
        
        faces = detector.detect_faces(img_array)
        if faces:
            x, y, w, h = faces[0]['box']
            face_crop = img_array[y:y+h, x:x+w]
            face_crop = cv2.resize(face_crop, (160, 160))
            embedding = embedder.embeddings([face_crop])[0]
            
            min_dist = float('inf')
            identity = 'Unknown'
            threshold = 0.9
            for db_name, db_emb in database.items():
                dist = np.linalg.norm(embedding - db_emb)
                if dist < min_dist:
                    min_dist = dist
                    identity = db_name
            
            if min_dist < threshold:
                st.success(f"Match: {identity} (distance: {min_dist:.2f})")
            else:
                st.warning(f"No match (closest: {identity} at {min_dist:.2f})")
            
            st.image(img, caption="Uploaded Image")
        else:
            st.error("No face detected!")

# Display current database
st.subheader("Current Database")
if database:
    st.write(list(database.keys()))
else:
    st.info("Database is empty. Add people via sidebar.")