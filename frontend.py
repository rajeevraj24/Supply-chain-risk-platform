import os
import pypdf
import requests
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from PIL import Image

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if api_key:
    groq_client = Groq(api_key=api_key)
else:
    groq_client = None

st.set_page_config(
    page_title="Autonomous Supply Chain AI Assistant", page_icon="🤖", layout="wide"
)

st.markdown(
    """
    <style>
    .stChatMessage { border-radius: 12px; padding: 12px; margin-bottom: 10px; }
    </style>
""",
    unsafe_allow_html=True,
)

# File uploader ko reset karne ke liye key state
if "port_uploader_key" not in st.session_state:
    st.session_state.port_uploader_key = 0

st.title("🛡️ Autonomous Supply Chain Risk & Compliance Agent")
st.markdown(
    "Chat with your AI logistics coordinator powered by Groq LLM, XGBoost ML, PyTorch Vision, and Qdrant RAG."
)

# --- SIDEBAR CONFIGURATION ---
with st.sidebar:
    st.header("⚙️ Shipment Parameters")
    lead_time = st.slider("Lead Time (Days)", 1.0, 30.0, 14.5, key="lead_time_slider")
    delay_rate = st.slider(
        "Historical Delay Rate", 0.0, 1.0, 0.25, key="delay_rate_slider"
    )
    order_value = st.number_input("Order Value ($)", value=55000.0)

    st.markdown("---")
    st.header("Risk Inputs")
    congestion_index = st.slider(
        "Port Congestion Index", 0.0, 1.0, 0.85, step=0.01, key="congestion_slider"
    )
    credit_score = st.slider(
        "Supplier Credit Score", 300.0, 850.0, 620.0, step=10.0, key="credit_slider"
    )

    st.subheader("🖼️ Port Image for Vision Analysis")
    uploaded_port_image = st.file_uploader(
        "Upload Port Image",
        type=["jpg", "jpeg", "png"],
        key=f"port_img_uploader_{st.session_state.port_uploader_key}",
    )

    image_path = "data/sample_images/port_sample.jpg"

    if uploaded_port_image is not None:
        try:
            os.makedirs("data/sample_images", exist_ok=True)
            with open(image_path, "wb") as f:
                f.write(uploaded_port_image.getbuffer())

            img = Image.open(image_path)
            st.image(img, caption="Uploaded Port Image", use_container_width=True)
        except Exception as e:
            st.error(f"Could not load image: {e}")
    else:
        if os.path.exists(image_path):
            try:
                img = Image.open(image_path)
                st.image(img, caption="Default Port Image", use_container_width=True)
            except Exception:
                pass
        else:
            st.info(
                "Tip: Upload a port image above to test PyTorch vision congestion analysis."
            )

    # Remove Port Image Button
    if uploaded_port_image is not None or os.path.exists(image_path):
        if st.button("🗑️ Remove Port Image", key="remove_port_img_btn"):
            if os.path.exists(image_path):
                os.remove(image_path)
            st.session_state.port_uploader_key += 1
            st.rerun()

    evaluate_btn = st.button("🚀 Run Risk Assessment API", key="run_risk_api_btn")

    st.markdown("---")
    st.subheader("📄 Contract & Document Intelligence")

    uploaded_file = st.file_uploader(
        "Upload Vendor Contract (PDF/TXT)",
        type=["pdf", "txt"],
        key="contract_uploader",
    )

    if uploaded_file is not None:
        st.success(f"File uploaded successfully: **{uploaded_file.name}**")
        if st.button("Analyze Contract Clauses", key="analyze_contract_btn"):
            with st.spinner("Analyzing contract via Groq LLM..."):
                try:
                    if uploaded_file.name.endswith(".pdf"):
                        pdf_reader = pypdf.PdfReader(uploaded_file)
                        file_text = ""
                        for page in pdf_reader.pages:
                            file_text += page.extract_text() or ""
                    else:
                        file_text = uploaded_file.read().decode(
                            "utf-8", errors="ignore"
                        )

                    prompt = f"""
                    You are an expert supply chain legal analyst. 
                    Review the following contract text and extract key SLA penalties, late delivery clauses, and risks:
                    
                    Contract Text:
                    {file_text[:4000]}
                    """

                    if groq_client:
                        completion = groq_client.chat.completions.create(
                            model="openai/gpt-oss-120b",
                            messages=[{"role": "user", "content": prompt}],
                            temperature=0.3,
                        )
                        analysis_result = completion.choices[0].message.content
                        st.markdown("### 📄 Contract RAG Analysis Result")
                        st.info(analysis_result)
                    else:
                        st.error("Groq API key missing for analysis.")
                except Exception as e:
                    st.error(f"Error analyzing contract: {str(e)}")

# --- SESSION STATE & CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am your Autonomous Supply Chain AI Agent. Ask me anything about logistics risks, or click the button in the sidebar to run a full risk assessment on the backend!",
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- API EVALUATION TRIGGER ---
if evaluate_btn:
    payload = {
        "lead_time_days": lead_time,
        "historical_delay_rate": delay_rate,
        "order_value": order_value,
        "port_congestion_index": congestion_index,
        "supplier_credit_score": credit_score,
        "image_path": image_path if os.path.exists(image_path) else "",
    }
    with st.chat_message("assistant"):
        with st.spinner("Evaluating shipment via ML, Vision & RAG engines..."):
            try:
                res = requests.post("http://127.0.0.1:8000/assess-risk", json=payload)
                if res.status_code == 200:
                    data = res.json()
                    reply = (
                        f"### 📊 Live Risk Assessment Report\n"
                        f"- **Final Risk Score:** `{data.get('final_risk_score', 'N/A')}`\n"
                        f"- **Tabular Delay Probability (XGBoost):** `{data.get('tabular_delay_probability', 'N/A')}`\n"
                        f"- **Visual Congestion Score (PyTorch):** `{data.get('visual_congestion_score', 'N/A')}`\n"
                        f"- **Relevant SLA Penalty (Qdrant RAG):** {data.get('relevant_sla_penalties', ['None'])[0] if data.get('relevant_sla_penalties') else 'None'}\n"
                        f"- **Agent Recommendation:** {data.get('agent_recommendation', 'N/A')}"
                    )
                else:
                    reply = "❌ Error connecting to FastAPI backend risk engine."
            except Exception as e:
                reply = f"❌ Connection failed: {str(e)}"

            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})

# --- GENERAL CHAT INPUT ---
if prompt := st.chat_input(
    "Ask about logistics strategy, supply chain risks, or contract details..."
):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("AI is thinking..."):
            if groq_client:
                try:
                    messages = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages
                    ]
                    completion = groq_client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=messages,
                        temperature=0.7,
                    )
                    reply = completion.choices[0].message.content
                except Exception as e:
                    reply = f"Groq API Error: {str(e)}"
            else:
                reply = "⚠️ Groq API key not found in your `.env` file. Please add `GROQ_API_KEY=your_key` to chat with the LLM."

            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})