# Medical-Agentic-Chatbot

conda create -n project python=3.14 -y

conda activate project

pip install -r requirements.txt

# Medical Agentic AI Chatbot

## Project Overview

Medical Agentic AI Chatbot is an AI-based application developed to make medical information easier to access and understand. It allows users to interact with an intelligent chatbot that retrieves relevant information from medical reference documents and generates responses based on the user's queries.

The system uses Agentic Retrieval-Augmented Generation (RAG) to combine document retrieval, external information search, and Large Language Models. It uses an AI agent workflow to manage information retrieval and response generation. The application also incorporates image understanding, voice interaction, and conversational memory to provide a more interactive experience.

## Objectives

- Develop an intelligent chatbot for accessing medical information.
- Implement Agentic RAG for relevant information retrieval and response generation.
- Integrate medical document search with external information retrieval.
- Maintain conversational context for follow-up queries.
- Enable image-based medical information interaction.
- Support voice-based communication.
- Develop an interactive and user-friendly web application.

## Key Features

- **AI-Powered Medical Chat:** Provides responses to medical-related questions using available knowledge sources.
- **Agentic RAG:** Uses LangGraph to coordinate information retrieval and response generation.
- **Medical Knowledge Search:** Retrieves relevant content from medical documents using vector similarity search.
- **External Information Retrieval:** Uses web search to obtain additional information when required.
- **Conversational Memory:** Maintains context across multiple interactions.
- **Image Understanding:** Processes uploaded images and describes visible features.
- **Voice Interaction:** Supports speech-to-text and text-to-speech communication.
- **Camera Interaction:** Enables image capture for visual input.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| FastAPI | API development |
| LangGraph | AI agent orchestration |
| OpenAI | Language and vision models |
| Pinecone | Vector database |
| Tavily | External web search |
| SQLite | Conversational memory |
| HTML, CSS, JavaScript | Frontend development |
| Whisper | Speech recognition |
| Text-to-Speech | Audio response generation |

## System Workflow

1. The user submits a medical-related query through the chatbot interface.
2. The FastAPI backend receives and processes the request.
3. The LangGraph agent manages the query and determines the appropriate workflow.
4. Pinecone retrieves relevant information from the medical knowledge base.
5. Tavily is used when additional external information is required.
6. The language model generates a response using the available information.
7. Conversation history is maintained to support follow-up questions.
8. The response is presented through the web interface, with voice output where supported.

## Project Structure

- `app/config.py` – Manages application settings and environment configurations.
- `app/knowledge.py` – Handles medical knowledge retrieval using Pinecone.
- `app/agent.py` – Implements the LangGraph agent workflow.
- `app/main.py` – Manages backend operations and API endpoints.
- `ingest.py` – Processes medical documents and stores their embeddings.
- `templates/index.html` – Provides the main chatbot interface.
- `static/style.css` – Defines the application design.
- `static/app.js` – Handles frontend interactions and user inputs.
- `data/` – Stores medical reference documents.
- `medical_memory.db` – Stores conversational memory when configured.

## Installation and Execution

### Requirements

- Python environment.
- OpenAI API key.
- Pinecone API key.
- Tavily API key (optional).
- Internet connection.
- Dependencies specified in `requirements.txt`.

### Setup

Install the required packages:

```bash
pip install -r requirements.txt
```

Configure the API credentials in the `.env` file.

### Prepare the Knowledge Base

Process the medical reference document:

```bash
python ingest.py --pdf data/medical_book.pdf
```

### Run the Application

Start the FastAPI server:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open the application:

**http://127.0.0.1:8000**

API documentation:

**http://127.0.0.1:8000/docs**

## Future Enhancements

- Integration of additional reliable and updated medical reference sources.
- Improved information retrieval and source verification.
- Enhanced image and live-camera capabilities.
- Improved conversational memory.
- Better data security and privacy management.
- Evaluation of response accuracy and system performance.

## Disclaimer

This application is developed for academic and informational purposes only. It does not provide medical diagnoses or prescribe treatments. AI-generated responses may contain inaccuracies and should not replace professional medical advice.

**Project Domain:** Artificial Intelligence, Generative AI, Agentic AI and Healthcare Information Systems.

