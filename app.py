import os
import yaml
import gradio as gr
import whisper
from gtts import gTTS
import tempfile
import traceback
from dotenv import load_dotenv
import uuid
# 1. Load Environment Variables and Config
load_dotenv(encoding="utf-8")

CONFIG_PATH = "configs/mimic.yaml"


with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

print("Loading Models...")

# 2. Initialize the LLM (Groq or Local Qwen)
use_groq = os.getenv("GROQ_API", "").lower() in ("true", "1", "yes")
if use_groq:
    print("🌐 Using Groq API (Cloud)...")
    from LLM import GroqLoader
    llm = GroqLoader()
else:
    print("💻 Using Local Qwen Model...")
    from LLM import QwenLoader
    qwen_path = config.get("inference", {}).get("qwen_path", "./models/Qwen3-8B")
    use_4bit = config.get("inference", {}).get("use_4bit", True)
    llm = QwenLoader(qwen_path, use_4bit=use_4bit)

# 3. Initialize Predictor and RAG
from LLM import PatientPredictor
from memory import TriPathRAG
from langgraph import build_clinical_graph

checkpoint_dir = config.get("inference", {}).get("checkpoint_dir", "checkpoints/mimic_v1_2")
predictor = PatientPredictor(checkpoint_dir)

try:
    tri_rag = TriPathRAG()
    print("✅ TriPathRAG loaded successfully.")
except Exception as e:
    print(f"⚠️ Warning: Could not load TriPathRAG. Error: {e}")
    tri_rag = None

agent = build_clinical_graph()
whisper_model = whisper.load_model("base")

# --- Helper Functions ---
def transcribe(audio_path):
    if audio_path is None: return ""
    try:
        return whisper_model.transcribe(audio_path)["text"].strip()
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""

def text_to_speech(text):
    if not text: return None
    try:
        tts = gTTS(text=text, lang="en")
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(tmp.name)
        return tmp.name
    except Exception as e:
        print(f"TTS error: {e}")
        return None

def agent_chat(user_text, age, creatinine, history):
    if not user_text:
        return history, ""

    patient_data = {
        "age": age, "creatinine": creatinine, "wbc": 12.0,
        "hemoglobin": 10.0, "bilirubin": 1.0, "n_diagnoses": 3, "gender": 1
    }

    try:
        # 1. Neural net prediction
        pred = predictor.predict_from_dict(patient_data)

        # 2. RAG — pass the REAL patient data, not "patient_0"
        rag_context = {"literature": [], "notes": [], "constraints": []}
        if tri_rag:
            rag_context = tri_rag.retrieve(user_text, patient_data)

        # 3. LangGraph with a unique thread_id (guaranteed fresh state)
        initial_state = {
            "patient_data": patient_data,
            "prediction": {"best_arm": 1, "cate": pred.get("cate", 0.0)},
            "rag_context": rag_context,
            "user_query": user_text,
            "banned_treatments": [],
        }
        final_state = agent.invoke(
            initial_state,
            config={"configurable": {"thread_id": str(uuid.uuid4())}},
        )
        answer = final_state.get("report", "No report generated.")

    except Exception as e:
        answer = f"Error processing request: {e}\n{traceback.format_exc()}"

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": answer})
    return history, ""

def speak_last_response(history):
    """Extracts the last assistant message and converts it to audio."""
    if not history:
        return None
    # Loop backwards to find the most recent assistant message
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            return text_to_speech(msg.get("content", ""))
    return None

# --- Build Gradio UI ---
with gr.Blocks(title="MIMIC Clinical AI") as demo:
    gr.Markdown("# 🩺 MIMIC-IV Clinical Agent")
    gr.Markdown(f"**Backend:** {'Groq Cloud' if use_groq else 'Local Qwen'} | **Device:** {config.get('training', {}).get('device', 'auto')}")
    
    with gr.Row():
        age = gr.Number(label="Patient Age", value=85)
        creatinine = gr.Number(label="Creatinine (mg/dL)", value=2.5)
    
    chatbot = gr.Chatbot(height=400)
    
    with gr.Row():
        txt = gr.Textbox(label="Ask a clinical question...", scale=4)
        mic = gr.Audio(sources=["microphone"], type="filepath", visible=False)
        
    with gr.Row():
        start_btn = gr.Button("🎤 Start Recording")
        stop_btn = gr.Button("⏹️ Stop Recording & Ask")
        # NEW BUTTON: Explicitly trigger the voice
        speak_btn = gr.Button("🔊 Read Answer Aloud", variant="primary")
        
    audio_out = gr.Audio(label="🔊 Agent Voice Response", autoplay=True)

    # --- Event Listeners ---
    
    # 1. Start Recording
    start_btn.click(fn=lambda: gr.update(visible=True), inputs=None, outputs=mic)

    # 2. Stop Recording -> Transcribe -> Agent Chat
    stop_btn.click(
        fn=lambda: gr.update(visible=False), inputs=None, outputs=mic
    ).then(
        fn=transcribe, inputs=mic, outputs=txt
    ).then(
        fn=agent_chat, inputs=[txt, age, creatinine, chatbot], outputs=[chatbot, txt]
    )
    
    # 3. Text Submit
    txt.submit(
        fn=agent_chat, inputs=[txt, age, creatinine, chatbot], outputs=[chatbot, txt]
    )

    # 4. Manual Voice Generation Button
    speak_btn.click(
        fn=speak_last_response,
        inputs=[chatbot],
        outputs=[audio_out]
    )

# Launch the app
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)