const sendBtn = document.getElementById('send-btn');
const userInput = document.getElementById('user-input');
const messages = document.getElementById('messages');

sendBtn.addEventListener('click', () => {
    const text = userInput.value.trim();
    if (text === "") return;

    // Add user message
    const userMsg = document.createElement('div');
    userMsg.textContent = "You: " + text;
    messages.appendChild(userMsg);

    // Simulated bot response
    const botMsg = document.createElement('div');
    botMsg.textContent = "Bot: This is a placeholder response.";
    messages.appendChild(botMsg);

    userInput.value = "";
    messages.scrollTop = messages.scrollHeight;
});
