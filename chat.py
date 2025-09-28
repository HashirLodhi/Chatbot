import random
import json
import torch
from flask import Flask, request, jsonify, render_template_string
try:
    from spellchecker import SpellChecker
    spell_checker = SpellChecker()
except ImportError:
    spell_checker = None
    print("SpellChecker not installed. Typos won't be corrected. Install with: pip install pyspellchecker")

# Placeholder for NeuralNet, tokenize, and bag_of_words (replace with your actual implementations)
class NeuralNet(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(NeuralNet, self).__init__()
        self.l1 = torch.nn.Linear(input_size, hidden_size)
        self.l2 = torch.nn.Linear(hidden_size, hidden_size)
        self.l3 = torch.nn.Linear(hidden_size, output_size)
        self.relu = torch.nn.ReLU()
    
    def forward(self, x):
        out = self.relu(self.l1(x))
        out = self.relu(self.l2(out))
        out = self.l3(out)
        return out

def tokenize(sentence):
    return sentence.lower().split()

def bag_of_words(tokenized_sentence, all_words):
    import numpy as np
    bag = np.zeros(len(all_words), dtype=np.float32)
    for idx, word in enumerate(all_words):
        if word in tokenized_sentence:
            bag[idx] = 1.0
    return bag

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load intents
with open('intents.json', 'r') as json_data:
    intents = json.load(json_data)

# Load model data
FILE = "data.pth"
data = torch.load(FILE)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data['all_words']
tags = data['tags']
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

def get_response(msg):
    if spell_checker:
        words = tokenize(msg)
        corrected_words = [spell_checker.correction(word) if spell_checker.correction(word) else word for word in words]
        msg = ' '.join(corrected_words)

    sentence = tokenize(msg)
    X = bag_of_words(sentence, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X).to(device)

    output = model(X)
    _, predicted = torch.max(output, dim=1)

    tag = tags[predicted.item()]
    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]
    
    if prob.item() > 0.80:
        for intent in intents['intents']:
            if tag == intent["tag"]:
                return random.choice(intent['responses'])
    
    return "I do not understand..."

# Flask app
app = Flask(__name__)

@app.route('/')
def index():
    return render_template_string('''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Chatbot</title>
    <style>
        * {
            box-sizing: border-box;
        }
        body {
            font-family: 'Arial', sans-serif;
            margin: 0;
            padding: 0;
            background-color: #f0f2f5;
        }
        .chatbot-container {
            position: fixed;
            bottom: 90px;
            right: 20px;
            width: 350px;
            max-height: 500px;
            background-color: #ffffff;
            border-radius: 15px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
            overflow: hidden;
            transition: all 0.3s ease;
            transform: scale(0);
            transform-origin: bottom right;
            z-index: 1000;
            display: none;
        }
        .chatbot-container.open {
            transform: scale(1);
            display: block;
        }
        .chatbot-header {
            background-color: #4a90e2;
            color: white;
            padding: 15px;
            font-size: 18px;
            font-weight: bold;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .chatbot-body {
            height: 400px;
            overflow-y: auto;
            padding: 15px;
            background-color: #f9f9f9;
        }
        .chatbot-footer {
            padding: 10px;
            background-color: #ffffff;
            border-top: 1px solid #eee;
            display: flex;
            align-items: center;
        }
        .chatbot-footer input {
            width: calc(100% - 70px);
            padding: 10px;
            border: 1px solid #ddd;
            border-radius: 20px;
            outline: none;
            font-size: 14px;
            margin-right: 10px;
        }
        .chatbot-footer button {
            padding: 10px 15px;
            border: none;
            background-color: #4a90e2;
            color: white;
            border-radius: 20px;
            cursor: pointer;
        }
        .chatbot-footer button:hover {
            background-color: #357abd;
        }
        .chatbot-toggle {
            position: fixed;
            bottom: 20px;
            right: 20px;
            background-color: #4a90e2;
            color: white;
            width: 60px;
            height: 60px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
            transition: all 0.3s ease;
            font-size: 24px;
            z-index: 1100;
        }
        .chatbot-toggle:hover {
            background-color: #357abd;
        }
        .message {
            margin: 10px 0;
            padding: 10px 15px;
            border-radius: 15px;
            max-width: 80%;
            font-size: 14px;
            line-height: 1.4;
        }
        .user-message {
            background-color: #4a90e2;
            color: white;
            margin-left: auto;
            border-bottom-right-radius: 5px;
        }
        .bot-message {
            background-color: #e4e6eb;
            color: #333;
            margin-right: auto;
            border-bottom-left-radius: 5px;
        }
        .close-btn {
            cursor: pointer;
            font-size: 20px;
        }
    </style>
</head>
<body>
    <div class="chatbot-toggle" onclick="toggleChatbot()">💬</div>
    <div class="chatbot-container" id="chatbot">
        <div class="chatbot-header">
            <span>Chat with Assistant</span>
            <span class="close-btn" onclick="toggleChatbot()">×</span>
        </div>
        <div class="chatbot-body" id="chatbot-body">
            <div class="message bot-message">Hello! I'm your friendly assistant. How can I help you today?</div>
        </div>
        <div class="chatbot-footer">
            <input type="text" id="user-input" placeholder="Type your message..." onkeypress="if(event.key === 'Enter') sendMessage()">
            <button onclick="sendMessage()">Send</button>
        </div>
    </div>

    <script>
        function toggleChatbot() {
            const chatbot = document.getElementById('chatbot');
            const toggleBtn = document.querySelector('.chatbot-toggle');
            console.log('Toggling chatbot:', chatbot.classList.contains('open') ? 'Closing' : 'Opening');
            chatbot.classList.toggle('open');
            toggleBtn.style.display = chatbot.classList.contains('open') ? 'none' : 'block';
        }

        function sendMessage() {
            const input = document.getElementById('user-input');
            const message = input.value.trim();
            if (!message) {
                console.log('Empty message, not sending');
                return;
            }

            const chatBody = document.getElementById('chatbot-body');
            const userMessage = document.createElement('div');
            userMessage.className = 'message user-message';
            userMessage.textContent = message;
            chatBody.appendChild(userMessage);
            console.log('User message added:', message);

            fetch('/get_response', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: message })
            })
            .then(response => response.json())
            .then(data => {
                const botMessage = document.createElement('div');
                botMessage.className = 'message bot-message';
                botMessage.textContent = data.response;
                chatBody.appendChild(botMessage);
                chatBody.scrollTop = chatBody.scrollHeight;
                console.log('Bot response added:', data.response);
            })
            .catch(error => console.error('Error fetching response:', error));

            input.value = '';
            chatBody.scrollTop = chatBody.scrollHeight;
        }
    </script>
</body>
</html>
    ''')

@app.route('/get_response', methods=['POST'])
def get_response_route():
    data = request.get_json()
    msg = data['message']
    response = get_response(msg)
    return jsonify({'response': response})

if __name__ == "__main__":
    app.run(debug=True)