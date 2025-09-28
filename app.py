
# app.py
import random
import json
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, render_template_string

# Optional spellchecker
try:
    from spellchecker import SpellChecker
    spell_checker = SpellChecker()
except ImportError:
    spell_checker = None
    print("SpellChecker not installed. Install with: pip install pyspellchecker")

# --- NLP UTILS (from nltk_utils.py) ---
import nltk
# Uncomment if running for the first time:
# nltk.download('punkt')
from nltk.stem.porter import PorterStemmer

stemmer = PorterStemmer()

def tokenize(sentence):
    return nltk.word_tokenize(sentence)

def stem(word):
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, words):
    sentence_words = [stem(word) for word in tokenized_sentence]
    bag = np.zeros(len(words), dtype=np.float32)
    for idx, w in enumerate(words):
        if w in sentence_words:
            bag[idx] = 1.0
    return bag

# --- NEURAL NET (from model.py) ---
class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        self.l1 = nn.Linear(input_size, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        out = self.relu(self.l1(x))
        out = self.dropout(out)
        out = self.relu(self.l2(out))
        out = self.dropout(out)
        out = self.l3(out)
        return out

# --- DEVICE & LOADING ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load intents
with open('intents.json', 'r') as f:
    intents = json.load(f)

# Load trained model data
FILE = "data.pth"
data = torch.load(FILE, map_location=device)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data['all_words']
tags = data['tags']
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

# --- RESPONSE LOGIC ---
def get_response(msg):
    # Optional spelling correction
    if spell_checker:
        words = tokenize(msg)
        corrected = []
        for word in words:
            corr = spell_checker.correction(word)
            corrected.append(corr if corr else word)
        msg = ' '.join(corrected)

    # Preprocess exactly as in training
    sentence = tokenize(msg)
    X = bag_of_words(sentence, all_words)
    X = torch.from_numpy(X).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        output = model(X)
        _, predicted = torch.max(output, dim=1)
        tag = tags[predicted.item()]
        probs = torch.softmax(output, dim=1)
        prob = probs[0][predicted.item()].item()

    # High confidence → return response
    if prob > 0.80:
        for intent in intents['intents']:
            if intent["tag"] == tag:
                return random.choice(intent['responses'])
    
    return "I do not understand..."

# --- FLASK APP ---
app = Flask(__name__)

@app.route('/')
def index():
    return render_template_string('''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Business Assistant</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #f5f7fa 0%, #e4edf5 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            position: relative;
            overflow: hidden;
        }
        
        /* 3D Coffee Bean Animation */
        .coffee-bean {
            position: absolute;
            width: 60px;
            height: 60px;
            background: linear-gradient(135deg, #6F4E37 0%, #8B5E3C 100%);
            border-radius: 50%;
            filter: blur(2px);
            opacity: 0.3;
            animation: float 8s ease-in-out infinite;
            z-index: 0;
        }
        
        .coffee-bean:nth-child(1) {
            top: 10%;
            left: 15%;
            animation-delay: 0s;
            width: 40px;
            height: 40px;
        }
        
        .coffee-bean:nth-child(2) {
            top: 20%;
            right: 20%;
            animation-delay: 2s;
            width: 50px;
            height: 50px;
        }
        
        .coffee-bean:nth-child(3) {
            bottom: 25%;
            left: 25%;
            animation-delay: 4s;
            width: 35px;
            height: 35px;
        }
        
        .coffee-bean:nth-child(4) {
            bottom: 15%;
            right: 15%;
            animation-delay: 6s;
            width: 45px;
            height: 45px;
        }
        
        @keyframes float {
            0%, 100% { transform: translateY(0px) rotate(0deg); }
            50% { transform: translateY(-20px) rotate(180deg); }
        }
        
        /* Chatbot Container */
        .chatbot-container {
            position: fixed;
            bottom: 20px;
            right: 20px;
            width: 320px;
            height: 480px;
            background: white;
            border-radius: 24px;
            box-shadow: 0 20px 50px rgba(74, 144, 226, 0.3);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            z-index: 1000;
            transform: translateZ(0);
            transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        }
        
        .chatbot-container:hover {
            transform: translateY(-5px);
            box-shadow: 0 25px 60px rgba(74, 144, 226, 0.4);
        }
        
        .chatbot-header {
            background: linear-gradient(135deg, #4a90e2 0%, #667eea 100%);
            color: white;
            padding: 20px;
            font-size: 18px;
            font-weight: 700;
            text-align: center;
            position: relative;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
        }
        
        .chatbot-header::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, transparent, #ff6b6b, transparent);
            animation: shine 3s infinite;
        }
        
        @keyframes shine {
            0% { transform: translateX(-100%); }
            100% { transform: translateX(100%); }
        }
        
        .chatbot-body {
            flex: 1;
            padding: 20px;
            overflow-y: auto;
            background: linear-gradient(to bottom, #f8fafc, #f1f5f9);
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        
        .message {
            max-width: 85%;
            padding: 14px 18px;
            margin: 6px 0;
            border-radius: 20px;
            line-height: 1.5;
            font-size: 14px;
            word-wrap: break-word;
            animation: fadeInUp 0.3s ease-out;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        
        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .user-message {
            background: linear-gradient(135deg, #4a90e2 0%, #667eea 100%);
            color: white;
            align-self: flex-end;
            border-bottom-right-radius: 6px;
            margin-left: auto;
        }
        
        .bot-message {
            background: white;
            color: #333;
            align-self: flex-start;
            border-bottom-left-radius: 6px;
            margin-right: auto;
            border: 1px solid #e2e8f0;
        }
        
        .chatbot-footer {
            display: flex;
            padding: 16px;
            background: white;
            border-top: 2px solid #edf2f7;
            gap: 10px;
        }
        
        .chatbot-footer input {
            flex: 1;
            padding: 14px 20px;
            border: 2px solid #e2e8f0;
            border-radius: 30px;
            outline: none;
            font-size: 14px;
            transition: all 0.3s ease;
            background: #f8fafc;
        }
        
        .chatbot-footer input:focus {
            border-color: #4a90e2;
            box-shadow: 0 0 0 3px rgba(74, 144, 226, 0.2);
            background: white;
        }
        
        .chatbot-footer button {
            padding: 14px 24px;
            background: linear-gradient(135deg, #4a90e2 0%, #667eea 100%);
            color: white;
            border: none;
            border-radius: 30px;
            cursor: pointer;
            font-weight: 600;
            font-size: 14px;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(74, 144, 226, 0.4);
        }
        
        .chatbot-footer button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(74, 144, 226, 0.6);
        }
        
        .chatbot-footer button:active {
            transform: translateY(0);
        }
        
        /* Toggle Button */
        .chatbot-toggle {
            position: fixed;
            bottom: 20px;
            right: 20px;
            width: 60px;
            height: 60px;
            background: linear-gradient(135deg, #4a90e2 0%, #667eea 100%);
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 24px;
            cursor: pointer;
            box-shadow: 0 6px 20px rgba(74, 144, 226, 0.5);
            z-index: 1001;
            animation: pulse 2s infinite;
            transition: all 0.3s ease;
        }
        
        .chatbot-toggle:hover {
            transform: scale(1.1);
            box-shadow: 0 8px 25px rgba(74, 144, 226, 0.7);
        }
        
        @keyframes pulse {
            0% { box-shadow: 0 0 0 0 rgba(74, 144, 226, 0.7); }
            70% { box-shadow: 0 0 0 15px rgba(74, 144, 226, 0); }
            100% { box-shadow: 0 0 0 0 rgba(74, 144, 226, 0); }
        }
        
        /* Typing Indicator */
        .typing-indicator {
            display: flex;
            align-items: center;
            gap: 4px;
            padding: 12px 18px;
            background: white;
            border-radius: 20px;
            border-bottom-left-radius: 6px;
            border: 1px solid #e2e8f0;
            align-self: flex-start;
            margin-right: auto;
        }
        
        .typing-dot {
            width: 8px;
            height: 8px;
            background: #94a3b8;
            border-radius: 50%;
            animation: bounce 1.5s infinite ease-in-out;
        }
        
        .typing-dot:nth-child(2) {
            animation-delay: 0.2s;
        }
        
        .typing-dot:nth-child(3) {
            animation-delay: 0.4s;
        }
        
        @keyframes bounce {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-5px); }
        }
        
        /* Responsive Design */
        @media (max-width: 480px) {
            .chatbot-container {
                width: calc(100% - 40px);
                height: 500px;
                bottom: 10px;
                right: 10px;
            }
            
            .chatbot-toggle {
                bottom: 10px;
                right: 10px;
            }
        }
    </style>
</head>
<body>
    <!-- Floating Coffee Beans for 3D Effect -->
    <div class="coffee-bean"></div>
    <div class="coffee-bean"></div>
    <div class="coffee-bean"></div>
    <div class="coffee-bean"></div>
    
    <!-- Chatbot Toggle Button -->
    <div class="chatbot-toggle" id="chatbot-toggle">
        💬
    </div>
    
    <!-- Chatbot Container -->
    <div class="chatbot-container" id="chatbot-container" style="display: none;">
        <div class="chatbot-header">
            Business Assistant
        </div>
        <div class="chatbot-body" id="chatbot-body">
            <div class="message bot-message">Hello! I'm your Business Assistant. How can I help you today?</div>
        </div>
        <div class="chatbot-footer">
            <input type="text" id="user-input" placeholder="Ask about services, hours, policies..." />
            <button onclick="sendMessage()">Send</button>
        </div>
    </div>

    <script>
        const toggleBtn = document.getElementById('chatbot-toggle');
        const chatbotContainer = document.getElementById('chatbot-container');
        const input = document.getElementById('user-input');
        const chatBody = document.getElementById('chatbot-body');
        
        // Toggle chatbot visibility
        toggleBtn.addEventListener('click', () => {
            if (chatbotContainer.style.display === 'none') {
                chatbotContainer.style.display = 'flex';
                input.focus();
            } else {
                chatbotContainer.style.display = 'none';
            }
        });
        
        input.focus();
        
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendMessage();
        });
        
        function appendMessage(text, sender) {
            const div = document.createElement('div');
            div.className = `message ${sender}-message`;
            div.textContent = text;
            chatBody.appendChild(div);
            chatBody.scrollTop = chatBody.scrollHeight;
        }
        
        function showTypingIndicator() {
            const typingDiv = document.createElement('div');
            typingDiv.className = 'typing-indicator';
            typingDiv.id = 'typing-indicator';
            typingDiv.innerHTML = '<div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>';
            chatBody.appendChild(typingDiv);
            chatBody.scrollTop = chatBody.scrollHeight;
        }
        
        function hideTypingIndicator() {
            const typingIndicator = document.getElementById('typing-indicator');
            if (typingIndicator) {
                typingIndicator.remove();
            }
        }
        
        function sendMessage() {
            const msg = input.value.trim();
            if (!msg) return;
            
            appendMessage(msg, 'user');
            input.value = '';
            showTypingIndicator();
            
            fetch('/get_response', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: msg })
            })
            .then(res => res.json())
            .then(data => {
                hideTypingIndicator();
                appendMessage(data.response, 'bot');
            })
            .catch(err => {
                console.error(err);
                hideTypingIndicator();
                appendMessage("Sorry, something went wrong.", 'bot');
            });
        }
    </script>
</body>
</html>
    ''')

@app.route('/get_response', methods=['POST'])
def get_response_route():
    try:
        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({'response': 'Invalid input.'}), 400
        msg = data['message']
        response = get_response(msg)
        return jsonify({'response': response})
    except Exception as e:
        print("Error:", e)
        return jsonify({'response': "Sorry, I encountered an error."}), 500

if __name__ == "__main__":
    # For production, use gunicorn or similar; debug=False in prod
    app.run(host='0.0.0.0', port=5000, debug=False)
