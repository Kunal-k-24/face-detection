import cv2
import numpy as np
from PIL import Image
import streamlit as st
from insightface.app import FaceAnalysis

# Initialize InsightFace with ArcFace model
@st.cache_resource
def load_face_analyzer():
    # Use 'buffalo_l' for higher accuracy (includes ArcFace)
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    # Try a more standard detection size
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app

def get_all_face_embeddings(image, analyzer):
    # Convert PIL image to numpy array (RGB)
    img_array = np.array(image)
    
    # Handle RGBA or other formats if necessary
    if img_array.shape[-1] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    
    # Convert RGB (PIL default) to BGR (OpenCV default for InsightFace)
    image_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Detect faces and extract features
    faces = analyzer.get(image_cv)
    
    if not faces:
        # Fallback 1: Try with a smaller detection size (good for low res)
        analyzer.prepare(ctx_id=0, det_size=(320, 320))
        faces = analyzer.get(image_cv)
        
        if not faces:
            # Fallback 2: Try with a larger detection size (good for high res/distant faces)
            analyzer.prepare(ctx_id=0, det_size=(1024, 1024))
            faces = analyzer.get(image_cv)
            
            # Reset to original size for next call consistency
            analyzer.prepare(ctx_id=0, det_size=(640, 640))
            
            if not faces:
                return []
    
    # Reset to original size if it was changed during fallbacks
    analyzer.prepare(ctx_id=0, det_size=(640, 640))
    
    face_data = []
    for face in faces:
        face_data.append({
            'embedding': face.embedding,
            'bbox': face.bbox.astype(int),
            'landmarks': face.kps.astype(int) if hasattr(face, 'kps') else None,
            'aligned_face': face.aimg
        })
    
    return face_data

def compute_cosine_similarity(vec1, vec2):
    # Normalize vectors
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # Compute cosine similarity: (A . B) / (||A|| * ||B||)
    similarity = np.dot(vec1, vec2) / (norm1 * norm2)
    return similarity

def main():
    st.set_page_config(page_title="ArcFace Reference Matcher", layout="wide")
    st.title("👤 ArcFace: Reference Person Search")
    st.write("Upload a **Reference Image** and a **Search Image** to find the person.")

    analyzer = load_face_analyzer()

    col1, col2 = st.columns(2)
    
    with col1:
        st.header("1. Reference Image")
        img1_file = st.file_uploader("Upload reference person", type=['jpg', 'jpeg', 'png'], key="ref_img")
    
    with col2:
        st.header("2. Search Image")
        img2_file = st.file_uploader("Upload image to search in", type=['jpg', 'jpeg', 'png'], key="search_img")

    if img1_file and img2_file:
        img1 = Image.open(img1_file)
        img2 = Image.open(img2_file)
        
        # 1. Extract Reference Face (Largest one)
        ref_faces = get_all_face_embeddings(img1, analyzer)
        
        # 2. Extract All Faces in Search Image
        search_faces = get_all_face_embeddings(img2, analyzer)
        
        res_col1, res_col2 = st.columns([1, 2])
        
        ref_emb = None
        if ref_faces:
            # Assume reference image has the person of interest (largest face)
            ref_face = max(ref_faces, key=lambda x: (x['bbox'][2]-x['bbox'][0]) * (x['bbox'][3]-x['bbox'][1]))
            ref_emb = ref_face['embedding']
            
            with res_col1:
                st.subheader("Reference Data")
                st.success("Reference Face Extracted")
                
                # Show reference info
                st.write("**Bounding Box:**")
                st.code(str(ref_face['bbox'].tolist()))
                
                # Convert BGR to RGB for display
                if ref_face['aligned_face'] is not None:
                    ref_rgb = cv2.cvtColor(ref_face['aligned_face'], cv2.COLOR_BGR2RGB)
                    st.image(ref_rgb, caption="Reference Person", width=150)
        else:
            res_col1.error("No face detected in Reference Image")

        if ref_emb is not None:
            with res_col2:
                st.subheader(f"Search Results ({len(search_faces)} faces found)")
                
                if not search_faces:
                    st.error("No faces found in search image.")
                else:
                    # Industry standard threshold for ArcFace
                    threshold = 0.5
                    matches_found = 0
                    
                    # Prepare image for drawing matches
                    search_img_cv = np.array(img2)
                    search_img_cv = cv2.cvtColor(search_img_cv, cv2.COLOR_RGB2BGR)
                    
                    for i, s_face in enumerate(search_faces):
                        similarity = compute_cosine_similarity(ref_emb, s_face['embedding'])
                        is_match = similarity >= threshold
                        
                        # OpenCV uses BGR: (Blue, Green, Red)
                        color = (0, 255, 0) if is_match else (0, 0, 255) # Green for match, Red for no match
                        label = "MATCH" if is_match else "No Match"
                        
                        # Draw on image
                        x1, y1, x2, y2 = s_face['bbox']
                        cv2.rectangle(search_img_cv, (x1, y1), (x2, y2), color, 4)
                        cv2.putText(search_img_cv, f"{label} ({similarity:.2f})", (x1, y1-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                        
                        if is_match:
                            matches_found += 1
                    
                    # Convert back to RGB for Streamlit display
                    search_img_rgb = cv2.cvtColor(search_img_cv, cv2.COLOR_BGR2RGB)
                    st.image(search_img_rgb, caption="Search Results (Green = Match, Red = No Match)", use_container_width=True)
                    
                    if matches_found > 0:
                        st.balloons()
                        st.success(f"✅ Found {matches_found} match(es) for the reference person!")
                    else:
                        st.warning("❌ Reference person not found in the search image.")

                    with st.expander("View Full Extraction Data (Search Image)"):
                        for i, s_face in enumerate(search_faces):
                            sim = compute_cosine_similarity(ref_emb, s_face['embedding'])
                            st.write(f"--- **Face {i+1}** ---")
                            st.write(f"**Similarity Score:** `{sim:.4f}`")
                            
                            st.write("**Bounding Box (x1, y1, x2, y2):**")
                            st.code(str(s_face['bbox'].tolist()))
                            
                            if s_face['landmarks'] is not None:
                                st.write("**Facial Landmarks:**")
                                st.dataframe(s_face['landmarks'], hide_index=True)
                            
                            st.write("**ArcFace Embedding (First 10 dims):**")
                            st.code(str(s_face['embedding'][:10].tolist()) + "...")
                            
                            if s_face['aligned_face'] is not None:
                                s_rgb = cv2.cvtColor(s_face['aligned_face'], cv2.COLOR_BGR2RGB)
                                st.image(s_rgb, caption=f"Aligned Face {i+1}", width=100)
            
            st.info(f"Threshold: {threshold} (ArcFace embeddings use a lower range than pixel intensity)")
            
            with st.expander("Technical Details"):
                st.write(f"Reference Embedding Size: {len(ref_emb)}")
                st.write(f"Search Image Faces Found: {len(search_faces)}")
                st.write("Model: ArcFace (InsightFace buffalo_l)")
                st.write("Metric: Cosine Similarity")

if __name__ == "__main__":
    main()
