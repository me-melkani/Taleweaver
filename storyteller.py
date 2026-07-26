import streamlit as st
import random
import os
from PIL import Image
from transformers import pipeline, BlipProcessor, BlipForConditionalGeneration
from gtts import gTTS

# --- 1. Page Setup ---
st.set_page_config(page_title="TaleWeaver AI", layout="wide")
st.title("📚 TaleWeaver: The AI Storyteller")
st.caption("Let's write a story together! Upload a photo, or start a sentence in the chat.")

# --- 2. Load Models ---
@st.cache_resource
def load_models():
    gpt2_model = pipeline("text-generation", model="gpt2")
    blip_proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_vision = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return gpt2_model, blip_proc, blip_vision

with st.spinner("Waking up the AI Storyteller..."):
    text_generator, processor, vision_model = load_models()

# --- 3. Chat History Setup ---
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Greetings, traveler! 🧙‍♂️ You can upload a photo in the sidebar to hear a story, or type a starting line here, and I will complete the tale for you!"}]

# --- 4. Sidebar: Vision Storyteller ---
with st.sidebar:
    st.header("🖼️ Photo to Story")
    st.write("Upload an image, and I will narrate a tale about it.")
    uploaded_file = st.file_uploader("Upload Image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file and st.button("Generate Audio Story"):
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Your Canvas")
        
        with st.spinner("Observing the image and writing the tale... 🪄"):
            inputs = processor(image, return_tensors="pt")
            out = vision_model.generate(**inputs)
            caption = processor.decode(out[0], skip_special_tokens=True)
            
            prompt = f"Once upon a time, there was {caption}. "
            story_res = text_generator(prompt, max_length=70, num_return_sequences=1)
            ai_story = story_res[0]["generated_text"]
            
            tts = gTTS(text=ai_story, lang='en')
            tts.save("vision_story.mp3")
            
            bot_reply = f"**I looked at your picture!** I saw: *{caption}*.\n\n**The Tale:** {ai_story}"
            st.session_state.messages.append({"role": "assistant", "content": bot_reply, "audio": "vision_story.mp3"})

# --- 5. Main Screen: Storyteller Chatbot ---
# Knowledge Base (Story-Themed)
responses = {
    "greetings": ["Hello there! Give me a half-written sentence, and I will finish the story for you.", "Welcome to the Story Tavern! Start a sentence, and let my AI magic complete it."],
    "idea": ["How about you start with: 'The spaceship landed silently...'?", "Try typing: 'Deep inside the haunted forest, I found a...'", "Start with: 'The king opened the mysterious box and saw...'"],
    "who_are_you": ["I am TaleWeaver, your AI co-author! I use GPT-2 to write stories and gTTS to speak them."],
    "goodbye": ["Farewell! May your life be a beautiful story.", "Goodbye! Come back when you want to weave another tale."]
}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "audio" in msg:
            st.audio(msg["audio"], format="audio/mp3")

user_input = st.chat_input("Write the starting line of a story, or ask for an 'idea'...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)
        
    text = user_input.lower()
    with st.chat_message("assistant"):
        with st.spinner("Weaving the story..."):
            
            # 1. Rule-based checks (Story Themed)
            if any(greet in text for greet in ["hi", "hello", "hey"]):
                reply = random.choice(responses["greetings"])
                audio_file = None
            elif "idea" in text or "prompt" in text:
                reply = random.choice(responses["idea"])
                audio_file = None
            elif "who are you" in text or "what are you" in text:
                reply = responses["who_are_you"][0]
                audio_file = None
            elif any(bye in text for bye in ["bye", "goodbye"]):
                reply = random.choice(responses["goodbye"])
                audio_file = None
                
            # 2. AI Story Completion (GPT-2 + Audio)
            else:
                # User ki aadhi line ko GPT-2 aage badhayega
                res = text_generator(user_input, max_length=60, num_return_sequences=1)
                reply = res[0]["generated_text"]
                
                # Uski awaaz banayega
                tts = gTTS(text=reply, lang='en')
                audio_file = "chat_story.mp3"
                tts.save(audio_file)
                
            st.write(reply)
            if audio_file:
                st.audio(audio_file, format="audio/mp3")
                st.session_state.messages.append({"role": "assistant", "content": reply, "audio": audio_file})
            else:
                st.session_state.messages.append({"role": "assistant", "content": reply})