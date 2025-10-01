# EduQuery

🎓 **AI-powered educational assistant** that transforms PDFs, DOCX, and PPTX files into interactive Q&A systems.

EduQuery is an intelligent question-answering system designed to help users query and extract information from educational resources across multiple subjects. It leverages advanced NLP models and provides a user-friendly chat interface via Streamlit.

**🐍 Python 3.11 Optimized** - Enhanced performance with the latest Python features and optimizations.

---

## Features

### Core Functionality
- **Subject-based Knowledge Bases:** Organized educational content for CMS, E-Commerce, IoT, and Multimedia
- **AI-Powered Q&A:** Advanced RAG (Retrieval-Augmented Generation) system using transformer models
- **Hybrid Retrieval:** Combines semantic (FAISS) and lexical (BM25) search for optimal results
- **Multi-format Document Support:** PDF, DOCX, PPTX processing with intelligent text extraction
- **Chat History:** SQLite-based conversation management with full message history
- **Real-time Processing:** Dynamic document indexing and query processing

### Technical Features
- **Centralized Logging:** BetterStack integration for monitoring and debugging
- **Cloud-Ready:** Optimized for Streamlit Cloud deployment with automatic fallbacks
- **Social Media Ready:** Optimized share previews for Twitter, LinkedIn, Facebook, and more
- **Cost-Optimized LLM:** 3-tier fallback system with Groq cloud inference
- **Memory Efficient:** Dynamic model loading/unloading to minimize resource usage
- **Admin Dashboard:** Built-in administration panel for system management
- **Extensible Architecture:** Modular design for easy subject and model additions

---

## Project Structure

```
app.py                  # Main Streamlit application
requirements.txt        # Python dependencies
.env                    # Environment variables (not committed)
.streamlit/             # Streamlit configuration and secrets
data/                   # Educational resources (PDFs, PPTs)
models/                 # Pre-trained NLP models (as submodules)
modules/                # Core Python modules for processing
├── custom_betterstack_handler.py  # Custom BetterStack logging handler
├── logging_config.py   # Centralized logging configuration
└── ...                 # Other application modules
indices/                # Index files for fast retrieval
```

---

## Setup Instructions

### 1. Clone the Repository

```
git clone https://github.com/Mihir-Panjikar/EduQuery.git
cd EduQuery
git submodule update --init --recursive
```

### 2. Install Python Dependencies

**Recommended: Python 3.11 for optimal performance**

```bash
pip install -r requirements.txt
```

> **Note**: Python 3.11 provides significant performance improvements (~10-25% faster) over earlier versions. See `PYTHON_311_OPTIMIZATION.md` for detailed optimizations.

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```bash
# Groq API Configuration (Required)
GROQ_API_KEY=your_groq_api_key_here

# Admin Panel Authentication (Optional - default provided)
ADMIN_PASSWORD="default"

# Storage Configuration
MODEL_PATH="models/all-mpnet-base-v2"
DATA_FOLDER="./data"
INDICES_FOLDER="./indices"
CONVERSATIONS_DB="conversations.db"

# Model Configuration (Auto-fallback enabled)
# Primary: llama-3.1-8b-instant (cheapest, fastest)
# Fallback 1: gemma2-9b-it (reliable alternative) 
# Fallback 2: mixtral-8x7b-32768 (high-quality backup)
```

⚠️ **Important**: Get your free Groq API key from [https://console.groq.com/keys](https://console.groq.com/keys)

### 4. Model Setup (Local Development)

**For Local Development** (with git submodules):
```bash
git submodule update --init --recursive
```

**For Cloud Deployment** (Streamlit Cloud):
- Models automatically download from HuggingFace Hub
- No manual setup required
- First startup takes 2-3 minutes for model download

**Smart Model Management**:
- Local: Uses git submodules if available
- Cloud: Automatically downloads from HuggingFace Hub  
- Fallbacks: Multiple model options for reliability

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

---

## 🏗️ Technical Architecture

### Tech Stack

#### **Frontend & UI**
- **Streamlit** (1.30.0+): Interactive web interface with chat functionality
- **Custom CSS**: Enhanced UI styling and responsive design

#### **Backend Processing**
- **Python 3.11**: Core application logic with optimized performance
- **SentenceTransformers** (2.2.2+): Semantic embeddings using `all-mpnet-base-v2`
- **FAISS** (1.7.4+): Fast semantic similarity search with CPU optimization
- **Rank-BM25** (0.2.2+): Lexical search and keyword matching

#### **Document Processing**
- **PyMuPDF**: High-performance PDF text extraction
- **pdfplumber**: Advanced PDF layout analysis
- **python-docx**: Word document processing  
- **python-pptx**: PowerPoint presentation parsing
- **Pillow**: Image processing for embedded graphics

#### **LLM Integration**
- **Groq Cloud API**: Fast, cost-effective inference
- **Primary Model**: `llama-3.1-8b-instant` ($0.05/$0.08 per 1M tokens)
- **Fallback Models**: `gemma2-9b-it`, `mixtral-8x7b-32768`
- **Rate Limiting**: Exponential backoff with token optimization

#### **Data Storage**
- **SQLite3**: Conversation history and message storage
- **JSON**: Index files and metadata storage
- **FAISS Indexes**: Binary semantic search indices

#### **Monitoring & Logging**
- **BetterStack (Logtail)**: Centralized logging and monitoring
- **Custom Handler**: Direct HTTP logging with retry logic
- **Error Tracking**: Exception capture with full tracebacks

### RAG Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Document      │    │   Text           │    │   Embedding     │
│   Processing    │───▶│   Chunking       │───▶│   Generation    │
│                 │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                        │                        │
         ▼                        ▼                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Metadata      │    │   BM25 Index     │    │   FAISS Index   │
│   Extraction    │    │   (Lexical)      │    │   (Semantic)    │
│                 │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                 │                        │
                                 ▼                        ▼
                       ┌──────────────────────────────────────────┐
                       │        Hybrid Retrieval System           │
                       │   (60% Semantic + 40% Lexical)          │
                       └──────────────────────────────────────────┘
                                         │
                                         ▼
                       ┌──────────────────────────────────────────┐
                       │         LLM Synthesis                   │
                       │    (Groq Cloud with Fallbacks)         │
                       └──────────────────────────────────────────┘
```

### Retrieval Strategy

1. **Document Processing**: Multi-format parsing with intelligent chunking
2. **Dual Indexing**: Semantic (FAISS) + Lexical (BM25) for comprehensive coverage
3. **Hybrid Search**: Weighted fusion (60% semantic, 40% lexical)
4. **Re-ranking**: Final semantic relevance scoring for precision
5. **Context Assembly**: Top-K results with source attribution
6. **LLM Synthesis**: Groq-powered answer generation with fallbacks

---

## 🚀 Cloud Deployment

### Streamlit Cloud Setup

1. **Fork this repository** to your GitHub account
2. **Remove git submodules** (optional, but recommended):
   ```bash
   git rm -r models/
   rm .gitmodules
   git commit -m "Remove submodules for cloud deployment"
   ```
3. **Deploy** from [share.streamlit.io](https://share.streamlit.io)
4. **Add secrets** in the Streamlit Cloud dashboard:
   ```toml
   [general]
   GROQ_API_KEY = "your_groq_api_key_here"
   MODEL_PATH = "sentence-transformers/all-MiniLM-L6-v2"
   ADMIN_PASSWORD = "your_secure_password"
   LOGGING_SOURCE_TOKEN = "your_betterstack_token"  # optional
   ```

**Important Notes**:
- 🚫 **Git submodules don't work on Streamlit Cloud**
- ✅ **Models auto-download** from HuggingFace Hub (2-3 min first startup)
- 💰 **Recommended cloud model**: `all-MiniLM-L6-v2` (smaller, faster)
- 🔧 **Smart fallbacks** handle model loading automatically
- 📱 **Share previews**: Automatically optimized for social media sharing

### Cost Optimization

The app is configured for minimal costs:
- **Primary Model**: `llama-3.1-8b-instant` ($0.05/$0.08 per 1M tokens)
- **Automatic Fallbacks**: gemma2-9b-it and mixtral-8x7b-32768
- **Token Limits**: 1000 max tokens per response
- **Rate Limiting**: Built-in exponential backoff
- **Expected Monthly Cost**: < $0.01 for typical educational usage

---

## 🔧 Model Fallback System

EduQuery includes a robust 3-tier fallback system:

1. **Primary**: `llama-3.1-8b-instant` - Fastest and cheapest
2. **Fallback 1**: `gemma2-9b-it` - Reliable alternative
3. **Fallback 2**: `mixtral-8x7b-32768` - High-quality backup

If the primary model fails (rate limits, maintenance, etc.), the system automatically tries the next available model. This ensures 99%+ uptime for your educational queries.

### 📱 Social Media Sharing

EduQuery is optimized for beautiful social media share previews:

- **Title**: "EduQuery - AI Educational Assistant" 🎓
- **Description**: "AI-powered educational assistant that transforms PDFs, DOCX, and PPTX files into interactive Q&A systems"
- **Preview Image**: Auto-generated screenshot of your app
- **Platforms**: Twitter, LinkedIn, Facebook, Discord, Slack, and more

Perfect for sharing your educational AI assistant with colleagues and students!

---

## Directory Overview

- **data/**: Contains subject folders (CMS, ECOM, IOT, Multimedia) with educational PDFs and PPTs.
- **models/**: Pre-trained transformer models (downloaded via submodules from HuggingFace).
- **modules/**: Python scripts for database, text extraction, synthesis, and more.
- **indices/**: Index files for fast document retrieval.
- **.env**: Environment variables (not committed; see sample above).

---

## 📊 Performance & Scalability

### Resource Optimization
- **Memory Efficient**: Dynamic model loading (loaded only during processing)
- **CPU Optimized**: FAISS-CPU for cloud compatibility
- **Token Efficient**: 300 token limit per response for cost control
- **Caching**: Persistent indices for fast query processing

### Supported Document Types
- **PDF**: Research papers, textbooks, presentations
- **DOCX**: Word documents, assignments, notes
- **PPTX**: Slide presentations, lecture materials
- **Mixed Content**: Automatic format detection and processing

### Scalability Features
- **Subject Isolation**: Independent knowledge bases per subject
- **Incremental Updates**: Add new documents without full reindexing
- **Cloud Native**: Designed for Streamlit Cloud with automatic scaling
- **Rate Limiting**: Built-in protection against API limits

---

## 🔧 Development & Customization

### Adding New Subjects

1. Create a new folder in `data/<subject_name>/`
2. Add educational materials (PDF, DOCX, PPTX)
3. Restart the application - automatic indexing will occur
4. New subject appears in the dropdown automatically

### Extending Document Types

Add support for new formats by:
1. Implementing extraction function in `modules/text_extraction.py`
2. Adding file extension handling in `modules/subject_processor.py`
3. Testing with sample documents

### Custom Models

Replace the embedding model by:
1. Updating `MODEL_PATH` in `.env`
2. Ensuring model compatibility with SentenceTransformers
3. Rebuilding indices (delete `indices/` folder and restart)

### API Integration

The modular design supports additional LLM providers:
- Modify `modules/synthesizer.py` for new APIs
- Add configuration in `.env` file
- Implement fallback strategies as needed

---

## 📚 Educational Use Cases

- **Student Q&A**: Interactive learning with course materials
- **Research Assistance**: Quick information retrieval from academic content
- **Study Guide Generation**: Contextual answers from textbooks
- **Lecture Support**: Real-time queries during educational sessions
- **Content Verification**: Cross-reference information across multiple sources

---

## 🛠️ Troubleshooting

### Common Issues

**Model Loading Errors**:
- Verify `MODEL_PATH` points to valid SentenceTransformer model
- Check disk space for model downloads
- Ensure git submodules are initialized

**Index Building Failures**:
- Check document permissions in `data/` folders
- Verify supported file formats (PDF, DOCX, PPTX)
- Monitor logs for specific error messages

**LLM API Errors**:
- Validate `GROQ_API_KEY` in environment variables
- Check API rate limits and quotas
- Verify internet connectivity for cloud inference

**Streamlit Cloud Deployment**:
- **Git Submodules Issue**: Remove `models/` and `.gitmodules` before deployment
- **Model Downloads**: Allow 2-3 minutes for first startup (models auto-download)
- **Secrets Configuration**: Add `GROQ_API_KEY` and `MODEL_PATH` to dashboard
- **Recommended Cloud Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Memory Issues**: Use `faiss-cpu` (not `faiss-gpu`) for cloud compatibility

---

## 📖 Documentation

- **`STREAMLIT_CLOUD_DEPLOYMENT.md`**: Complete cloud deployment guide with submodules solution
- **`LOGGING_INTEGRATION_COMPLETE.md`**: BetterStack logging setup and configuration
- **`check_deployment.py`**: Automated deployment readiness checker
- **`DEPLOYMENT.md`**: General deployment instructions and best practices
- **`COST_OPTIMIZATION.md`**: Cloud cost management and optimization strategies
- **`ADMIN_GUIDE.md`**: Administrative features and system management

---

## 🎯 Key Technical Achievements

### Advanced RAG Implementation
- **Hybrid Retrieval**: Semantic + Lexical search fusion for comprehensive results
- **Multi-stage Ranking**: FAISS → BM25 → Semantic re-ranking pipeline
- **Context Optimization**: Intelligent chunking and context window management
- **Source Attribution**: Full traceability of answer sources

### Production-Ready Features
- **Robust Error Handling**: Comprehensive exception management with logging
- **Graceful Degradation**: Multiple fallback strategies for reliability
- **Resource Management**: Dynamic loading/unloading for memory efficiency
- **Monitoring Integration**: Real-time logging and performance tracking

### Cloud-Optimized Architecture
- **Cost-Effective**: Sub-$0.01 monthly operational cost for typical usage
- **Scalable**: Horizontal scaling with independent subject processing
- **Resilient**: Multi-tier fallback system for 99%+ uptime
- **Maintainable**: Modular design with clear separation of concerns

---

## 📋 Complete Tech Stack Summary

| Category | Technology | Version | Purpose |
|----------|------------|---------|---------|
| **Frontend** | Streamlit | 1.30.0+ | Web UI & Chat Interface |
| **Backend** | Python | 3.8+ | Core Application Logic |
| **Embeddings** | SentenceTransformers | 2.2.2+ | Semantic Understanding |
| **Model** | all-mpnet-base-v2 | Latest | Text Embeddings |
| **Vector DB** | FAISS | 1.7.4+ | Semantic Search |
| **Lexical Search** | Rank-BM25 | 0.2.2+ | Keyword Matching |
| **LLM API** | Groq Cloud | 0.4.1+ | Answer Generation |
| **Database** | SQLite3 | Built-in | Chat History |
| **Document Processing** | PyMuPDF, pdfplumber | Latest | PDF Extraction |
| **Office Docs** | python-docx, python-pptx | Latest | DOCX/PPTX Processing |
| **Logging** | BetterStack | Custom | Monitoring & Debugging |
| **Deployment** | Streamlit Cloud | - | Cloud Hosting |

---

## License

This project is for educational and research purposes. See the repository for license details.

---