import streamlit as st
import PyPDF2
import io
import ollama
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision import models

# ------------------ Page Setup ------------------
st.set_page_config(
    page_title="🤖 AI Resume & Image Analyzer",
    page_icon="🧩",
    layout="wide"
)


# ------------------ Centered Title & Instructions ------------------
with st.container():
    col1, col2, col3 = st.columns([1, 2, 1]) 
    with col2:
        st.title("AI Resume & Image Analyzer")
        st.markdown("""
       Analyze your resume with cutting-edge AI and classify images effortlessly, perfect for job seekers and curious minds alike

        1. **Resume Analyzer** 
        2. **Image Classifier**

        Upload your files and get instant AI-powered analysis.
        """)
st.markdown(
    """
    <style>
    /* Center Streamlit tabs */
    div[role="tablist"] {
        display: flex;
        justify-content: center;
    }

    /* Optional: style active tab */
    div[role="tab"]:hover {
        background-color: #f0f0f0;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------ Tabs ------------------
tab1, tab2 = st.tabs(["Resume Analyzer", "Image Classifier"])

# ------------------ Tab 1: Resume Analyzer ------------------
with tab1:
    with st.container():
        col1, col2, col3 = st.columns([1, 2, 1])  
        with col2:
            st.header("Upload Your Resume")
            uploaded_file = st.file_uploader("Upload your Resume (PDF or TXT)", type=["pdf", "txt"])
            job_role = st.text_input("Enter the job role you're targeting (optional)")
            analyze_resume_btn = st.button("Analyze Resume")

        
            def extract_text_from_pdf(pdf_file):
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                text = ""
                for page in pdf_reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
                return text

            def extract_text_from_file(uploaded_file):
                if uploaded_file.type == "application/pdf":
                    return extract_text_from_pdf(io.BytesIO(uploaded_file.read()))
                return uploaded_file.read().decode("utf-8")

            
            def analyze_resume(prompt):
                response = ollama.chat(
                    model="llama3",
                    messages=[
                        {"role": "system", "content": "You are an expert resume reviewer with HR experience."},
                        {"role": "user", "content": prompt}
                    ]
                )
                return response['message']['content']

            if analyze_resume_btn and uploaded_file:
                try:
                    file_content = extract_text_from_file(uploaded_file)
                    if not file_content.strip():
                        st.error("File is empty!")
                        st.stop()

                    prompt = f"""
Please analyze this resume and suggest improvements for 
{job_role if job_role else 'general job applications'}.

Resume:
{file_content}

Provide:
- Strengths
- Weaknesses
- Improvements
- ATS optimization tips
"""
                    with st.spinner("Analyzing resume..."):
                        result = analyze_resume(prompt)

                    st.markdown("### 📊 Analysis Results")
                    st.write(result)

                except Exception as e:
                    st.error(f"Error: {str(e)}")

# ------------------ Tab 2: Image Classifier ------------------
with tab2:
    with st.container():
        col1, col2, col3 = st.columns([1, 2, 1])  # center column
        with col2:
            st.header("Image Classification Tool")
            uploaded_image = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg","jpeg","png"], key="img")
            classify_image_btn = st.button("Classify Image")

            # Load pretrained model
            @st.cache_resource
            def load_model():
                model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                model.eval()
                return model

            model = load_model()

            # Transform function
            def transform_image(image):
                if image.mode != "RGB":
                    image = image.convert("RGB")  # Convert RGBA or grayscale to RGB
                preprocess = transforms.Compose([
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
                ])
                return preprocess(image).unsqueeze(0)

            # Classify
            def classify_image(image):
                input_tensor = transform_image(image)
                with torch.no_grad():
                    outputs = model(input_tensor)
                    _, predicted = torch.max(outputs, 1)
                labels = models.ResNet18_Weights.DEFAULT.meta["categories"]
                return labels[predicted.item()]

            if uploaded_image:
                image = Image.open(uploaded_image)
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                if classify_image_btn:
                    with st.spinner("Classifying image..."):
                        label = classify_image(image)
                    st.success(f"Predicted Class: **{label}**")

# ------------------ About / Info Section ------------------
with st.container():
    st.markdown("---")  

    col1, col2, col3 = st.columns([1, 2, 1])  
    with col2:
        st.subheader("💡 How It Works")
        st.markdown("""
        1. **Resume Analyzer:**  
           - Upload your resume in PDF or TXT format.  
           - Optionally enter the job role you are targeting.  
           - The AI (LLaMA3) provides structured feedback with strengths, weaknesses, improvements, and ATS optimization tips.  

        2. **Image Classifier:**  
           - Upload an image (JPG/PNG).  
           - The pretrained ResNet18 model classifies the image into one of 1000 categories.  
           - Results are displayed instantly with the image preview.
        """)

        st.subheader("🎯 Benefits for the User")
        st.markdown("""
        - Save time by getting **instant AI feedback** on resumes.  
        - **Improve your resume** for specific job roles.  
        - Get a **quick image classification** without any setup.  
        - Easy to use with **all content centered** and clear instructions.
        """)

        st.subheader("📝 Work Done by")
        st.markdown("""
        **Krina Patel**  
        - Developed the **Resume Analyzer** using local LLaMA3 AI.  
        - Integrated **Image Classifier** with pretrained ResNet18.  
        - Implemented a **clean, centered, professional UI** in Streamlit.  
        - Ensured **user-friendly experience**, including spinners and error handling.
        """)