# app.py
import streamlit as st
import random
import json
import torch
import pandas as pd
from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

# 1. Page Configuration
st.set_page_config(page_title="Watch Store AI", page_icon="⌚")

# 2. Load Model Efficiently (Cache use karke taake speed fast rahay)
@st.cache_resource
def load_model():
    with open('intents.json', 'r') as json_data:
        intents = json.load(json_data)

    FILE = "data.pth"
    data = torch.load(FILE)

    input_size = data["input_size"]
    hidden_size = data["hidden_size"]
    output_size = data["output_size"]
    all_words = data['all_words']
    tags = data['tags']
    model_state = data["model_state"]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = NeuralNet(input_size, hidden_size, output_size).to(device)
    model.load_state_dict(model_state)
    model.eval()

    return model, all_words, tags, intents, device

model, all_words, tags, intents, device = load_model()

# 3. Web App UI Design
st.title("⌚ Multan Watch Store Assistant")
st.write("Salam! Main aapke father ki watch shop ka AI assistant hn. Watches ke mutaliq koi bhi sawal puchein.")

# 4. Chat History Initialize karna
if "messages" not in st.session_state:
    st.session_state.messages = []

# Purani chat ko screen par dikhana
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. User Input & AI Brain Processing
if prompt := st.chat_input("Apna sawal yahan likhein (e.g., Kya waterproof watch hai?)..."):
    
    # User ka message screen par dikhana
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # --- AI Brain Processing start ---
    sentence = tokenize(prompt)
    X = bag_of_words(sentence, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X).to(device)

    output = model(X)
    _, predicted = torch.max(output, dim=1)
    tag = tags[predicted.item()]

    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]

   # Threshold set to 75%
    if prob.item() > 0.75:
        # --- NAYA LIVE INVENTORY LOGIC ---
        if tag == "stock_availability":
            try:
                # 1. Live file read karna
                df = pd.read_csv('inventory.csv')
                # 2. Jo watches available hain sirf wo nikalna
                available_stock = df[df['Status'] == 'Available']
                
                if not available_stock.empty:
                    items = []
                    for index, row in available_stock.iterrows():
                        items.append(f"• **{row['Brand']} {row['Model']}** (Rs. {row['Price']})")
                    
                    bot_response = "Sir, abhi hamare stock mein yeh watches available hain:\n\n" + "\n".join(items)
                else:
                    bot_response = "Maazrat sir, abhi hamara sara stock sold out ho chuka hai. Nayi lot jald aayegi!"
            
            except FileNotFoundError:
                bot_response = "[System Error]: Inventory file background mein connect nahi hui."
        
        # --- BAQI NORMAL JSON LOGIC ---
        else:
            for intent in intents['intents']:
                if tag == intent["tag"]:
                    bot_response = random.choice(intent['responses'])
    else:
        bot_response = "Maazrat, main aapka sawal nahi samjha. Kya aap thora wazeh kar sakte hain?"

    # --- AI Brain Processing end ---

    # Bot ka jawab screen par dikhana
    with st.chat_message("assistant"):
        st.markdown(bot_response)
    st.session_state.messages.append({"role": "assistant", "content": bot_response})