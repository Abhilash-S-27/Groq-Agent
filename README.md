Deployed link : https://groq-agent-5.onrender.com/

# 🤖 Groq-Agent – AI Research Assistant

An AI-powered research assistant built using **Python, Groq LLM and LangChain**. It helps users research topics, retrieve information from multiple sources, and generate structured research responses using intelligent tool calling.

## 🚀 Features

- **AI-Powered Research:** Uses Groq's LLM for intelligent responses.
- **Wikipedia Search:** Retrieves factual information from Wikipedia.
- **Web Search:** Searches the web using DuckDuckGo.
- **Tool Calling:** Automatically selects tools to answer user queries.
- **Structured Output:** Generates organized research responses in JSON format.
- **Chat History:** Maintains conversation history across queries.
- **Save Research:** Saves research results into files.
- **Web Interface:** Interactive interface built using Flask.
- **Live Progress:** Displays tool execution progress using Server-Sent Events (SSE).

## 🛠️ Technologies Used

- Python
- Groq API
- LangChain
- Flask
- Pydantic
- HTML
- CSS
- JavaScript
- Wikipedia API
- DuckDuckGo Search

## 📁 Project Structure

```text
Groq-Agent/
│
├── templates/
│   └── index.html
│
├── app.py
├── main.py
├── tools.py
├── test_api.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/Abhilash-S-27/Groq-Agent.git
```

**2. Navigate to the project directory**

```bash
cd Groq-Agent
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure API Key**

Create a `.env` file in the project directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

## ▶️ How to Run

**Option 1: Run using the terminal**

```bash
python main.py
```

**Option 2: Run using the Flask web interface**

```bash
python app.py
```

Open your browser and visit:

```text
http://localhost:5000
```

## 🔍 How It Works

1. User enters a research query.
2. The Groq LLM processes the query.
3. LangChain determines which tools are required.
4. The agent calls Wikipedia or DuckDuckGo search tools.
5. Retrieved information is processed by the AI model.
6. The agent generates a structured research response.
7. Results are displayed to the user or saved when requested.

## 🔐 Security

- Store API keys in `.env`.
- Never upload API keys or passwords to GitHub.
- Keep sensitive environment variables private.

## 👨‍💻 Author

**Abhilash S**

GitHub: [Abhilash-S-27](https://github.com/Abhilash-S-27)

---

⭐ If you find this project useful, consider giving it a star!
