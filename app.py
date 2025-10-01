import streamlit as st
import os
from datetime import datetime
from dotenv import load_dotenv
from modules.database_utils import (
    initialize_database, create_conversation, save_message,
    fetch_conversations, fetch_conversation_messages,
    delete_all_conversations, delete_conversation, update_conversation_title
)
from modules.application import process_query
from modules.data_manager import (
    initialize_change_tracking, check_index_status, 
    rebuild_subject_index
)
from modules.logging_config import init_app_logging

# Initialize BetterStack logging
logger = init_app_logging()

# Load environment variables from .env file (for local development)
# In Streamlit Cloud, use secrets.toml instead
load_dotenv(dotenv_path=".env")

# --- Database Initialization ---
initialize_database()

# Configuration loading (works for both local development and Streamlit Cloud)
def get_config_value(key: str, default: str = "") -> str:
    """Get configuration value from Streamlit secrets or environment variables."""
    try:
        # Try Streamlit secrets first (for cloud deployment)
        return st.secrets["general"][key]
    except (KeyError, FileNotFoundError):
        # Fall back to environment variables (for local development)
        return os.getenv(key, default)

MODEL_PATH = get_config_value("MODEL_PATH", "models/all-mpnet-base-v2")
DATA_FOLDER = get_config_value("DATA_FOLDER", "./data")
INDICES_FOLDER = get_config_value("INDICES_FOLDER", "./indices")

# Ensure folders exist
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(INDICES_FOLDER, exist_ok=True)
if MODEL_PATH and os.path.dirname(MODEL_PATH):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []  # Current conversation messages

if "current_conversation_id" not in st.session_state:
    st.session_state.current_conversation_id = None

if "conversation_title" not in st.session_state:
    st.session_state.conversation_title = None

# Configure page for optimal share previews
st.set_page_config(
    page_title="EduQuery - AI Educational Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/Mihir-Panjikar/EduQuery/issues',
        'Report a bug': 'https://github.com/Mihir-Panjikar/EduQuery/issues/new',
        'About': """
        # EduQuery - AI Educational Assistant 🎓
        
        **AI-powered Q&A system for educational resources**
        
        Transform your educational materials into interactive knowledge bases with:
        - 📚 Multi-subject document processing (PDF, DOCX, PPTX)
        - 🧠 Advanced AI-powered question answering
        - 🔍 Hybrid semantic + lexical search
        - 💬 Interactive chat interface
        
        Built with Python 3.11, Streamlit, and powered by Groq LLM.
        
        **GitHub**: https://github.com/Mihir-Panjikar/EduQuery
        """
    }
)

# Apply dark mode CSS styling
st.markdown("""
<style>
    /* Dark mode styling */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #262730;
    }
    
    /* Chat message styling */
    .stChatMessage {
        background-color: #262730;
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
    }
    
    /* Input field styling */
    .stTextInput > div > div > input {
        background-color: #262730;
        color: #fafafa;
        border: 1px solid #444;
    }
    
    /* Button styling */
    .stButton > button {
        background-color: #00d4aa;
        color: #0e1117;
        border: none;
        border-radius: 5px;
        font-weight: bold;
    }
    
    .stButton > button:hover {
        background-color: #00b894;
        color: #0e1117;
    }
    
    /* Selectbox styling */
    .stSelectbox > div > div {
        background-color: #262730;
    }
    
    /* Info/success/warning boxes */
    .stAlert {
        background-color: #262730;
        border-left: 4px solid #00d4aa;
    }
    
    /* Code blocks */
    .stCodeBlock {
        background-color: #1e1e2e;
        border: 1px solid #444;
    }
    
    /* Metrics styling */
    .metric-container {
        background-color: #262730;
        padding: 10px;
        border-radius: 5px;
        border: 1px solid #444;
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: #00d4aa;
    }
    
    /* File uploader styling */
    .stFileUploader {
        background-color: #262730;
        border: 2px dashed #444;
        border-radius: 5px;
    }
    
    /* Progress bar styling */
    .stProgress > div > div {
        background-color: #00d4aa;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
.main-header {
    font-size: 2.5rem !important;
    color: #1E88E5 !important;
}
.sub-header {
    font-size: 1.5rem !important;
    color: #424242 !important;
}
.stButton>button {
    background-color: #1E88E5;
    color: white;
    border-radius: 5px;
    padding: 0.5rem 1rem;
    font-size: 1rem;
}
.code-block {
    background-color: #f5f5f5;
    border-radius: 5px;
    padding: 1rem;
}
.chat-title-input {
    border: none;
    background: transparent;
    font-size: 1rem;
    font-weight: bold;
    width: 100%;
    padding: 5px;
    margin: 5px 0;
}
</style>
""", unsafe_allow_html=True)


# --- Core Application Logic Setup ---

def get_subjects(data_folder):
    try:
        return [d for d in os.listdir(data_folder) if os.path.isdir(os.path.join(data_folder, d))]
    except FileNotFoundError:
        return []


def check_missing_indices(subjects, indices_folder):
    missing = []
    for subject in subjects:
        index_path = os.path.join(indices_folder, subject)
        # Example check: look for a specific index file like faiss_index.idx
        if not os.path.exists(os.path.join(index_path, "faiss_index.idx")):
            missing.append(subject)
    return missing


def auto_build_missing_indices(subjects, data_folder, indices_folder, model_path):
    """
    Automatically check and build missing indices on application startup.
    Returns list of subjects that were processed and their results.
    """
    missing_subjects = []
    build_results = {}
    
    # Check which subjects need indices
    for subject in subjects:
        index_status = check_index_status(subject)
        if not index_status["exists"]:
            missing_subjects.append(subject)
    
    if not missing_subjects:
        logger.info("✅ All subject indices are available.")
        return build_results
    
    logger.info(f"🔄 Found {len(missing_subjects)} subjects with missing indices: {missing_subjects}")
    
    # Initialize session state for progress tracking if needed
    if "auto_build_progress" not in st.session_state:
        st.session_state.auto_build_progress = {}
    
    # Build missing indices
    for subject in missing_subjects:
        logger.info(f"🔨 Building index for subject: {subject}")
        try:
            success = rebuild_subject_index(subject, data_folder, indices_folder, model_path)
            build_results[subject] = {
                "success": success,
                "message": "Successfully built index" if success else "Failed to build index"
            }
            if success:
                logger.info(f"✅ Successfully built index for {subject}")
            else:
                logger.error(f"❌ Failed to build index for {subject}")
        except Exception as e:
            build_results[subject] = {
                "success": False,
                "message": f"Error: {str(e)}"
            }
            logger.error(f"❌ Error building index for {subject}: {e}")
    
    return build_results


def show_auto_build_status(build_results):
    """
    Show the status of automatic index building if any occurred.
    """
    if not build_results:
        return
    
    st.info("🔄 **Automatic Index Building Results:**")
    
    success_count = sum(1 for result in build_results.values() if result["success"])
    total_count = len(build_results)
    
    if success_count == total_count:
        st.success(f"✅ Successfully built indices for {success_count} subjects!")
    elif success_count > 0:
        st.warning(f"⚠️ Built {success_count}/{total_count} indices successfully.")
    else:
        st.error(f"❌ Failed to build indices for all {total_count} subjects.")
    
    # Show details in expandable section
    with st.expander("📋 View Details", expanded=False):
        for subject, result in build_results.items():
            if result["success"]:
                st.success(f"✅ **{subject}**: {result['message']}")
            else:
                st.error(f"❌ **{subject}**: {result['message']}")


def initialize_subject(subject, data_folder, indices_folder, model_path):
    """
    Builds the index for a given subject using the actual application logic (EduQueryCore).
    Returns True if successful, False otherwise.
    """
    try:
        from modules.application import EduQueryCore
    except ImportError as e:
        logger.error(f"Could not import EduQueryCore: {e}")
        return False

    try:
        core = EduQueryCore(model_path, data_folder, indices_folder)
        logger.info(f"Initializing index for {subject} using EduQueryCore...")
        result = core.initialize_subject(subject)
        if result:
            logger.info(f"Successfully initialized index for {subject}.")
        else:
            logger.error(f"Failed to initialize index for {subject}.")
        return result
    except Exception as e:
        logger.error(f"Failed to initialize {subject}: {e}")
        return False


def start_new_conversation(subject=None):
    """Starts a new conversation and sets it as the current conversation."""
    # Default title is based on the subject and current time
    title = f"{subject}" if subject else "New Conversation"
    title += f" - {datetime.now().strftime('%I:%M %p')}"

    # Create the conversation in the database
    conversation_id = create_conversation(title, subject)

    # Update session state
    st.session_state.current_conversation_id = conversation_id
    st.session_state.conversation_title = title
    st.session_state.messages = []  # Clear current messages
    return conversation_id


def load_conversation(conversation_id):
    """Loads an existing conversation into the session state."""
    if conversation_id:
        messages = fetch_conversation_messages(conversation_id)
        st.session_state.messages = messages
        st.session_state.current_conversation_id = conversation_id

        # Find the conversation title and subject from the currently displayed conversations
        for conv in st.session_state.get('conversations', []):
            if conv['id'] == conversation_id:
                st.session_state.conversation_title = conv['title']
                
                # Automatically change subject configuration to match the conversation's subject
                conversation_subject = conv.get('subject')
                if conversation_subject:
                    # Get available subjects to validate the conversation's subject still exists
                    available_subjects = get_subjects(DATA_FOLDER)
                    if conversation_subject in available_subjects:
                        # Check if we're actually changing the subject
                        if st.session_state.selected_subject != conversation_subject:
                            st.session_state.selected_subject = conversation_subject
                            st.session_state.subject_switched_notification = True
                            logger.info(f"Switched to subject '{conversation_subject}' for conversation '{conv['title']}'")
                    else:
                        logger.warning(f"Subject '{conversation_subject}' from conversation no longer exists. Available subjects: {available_subjects}")
                break
    else:
        st.session_state.messages = []
        st.session_state.current_conversation_id = None
        st.session_state.conversation_title = None


subjects = get_subjects(DATA_FOLDER)
if "selected_subject" not in st.session_state:
    st.session_state.selected_subject = subjects[0] if subjects else None

# Initialize change tracking for the session
initialize_change_tracking()

# Automatic index building on startup
# Check if auto-build is enabled (default: True)
auto_build_enabled = get_config_value("AUTO_BUILD_INDICES", "true").lower() == "true"

if subjects and auto_build_enabled and "auto_build_completed" not in st.session_state:
    with st.spinner("🔄 Checking and building missing indices..."):
        build_results = auto_build_missing_indices(subjects, DATA_FOLDER, INDICES_FOLDER, MODEL_PATH)
        st.session_state.auto_build_completed = True
        st.session_state.build_results = build_results
        
        # Show results if any building occurred
        if build_results:
            show_auto_build_status(build_results)
elif not subjects:
    st.warning("📂 No subjects found in data folder. Please add some educational content via the Admin Panel.")

# --- UI Rendering ---

st.markdown('<h1 class=\"main-header\">📚 EduQuery (AI-Powered Q&A System)</h1>',
            unsafe_allow_html=True)
st.markdown('<h3 class="sub-header">Ask questions based on subject-specific knowledge bases!</h3>',
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Configuration")
    # Use selected_subject from session state if available
    selected_subject_sidebar = st.selectbox(
        "Select Subject:",
        subjects,
        index=subjects.index(
            st.session_state.selected_subject) if st.session_state.selected_subject in subjects else 0,
        key="sidebar_subject_selector"
    )
    # Update session state if selection changes
    if selected_subject_sidebar != st.session_state.selected_subject:
        st.session_state.selected_subject = selected_subject_sidebar
        # Don't clear messages when subject changes, that will be handled by conversation management
        st.rerun()  # Rerun to update main page context if needed

    # Show notification if subject was auto-switched from conversation loading
    if hasattr(st.session_state, 'subject_switched_notification') and st.session_state.subject_switched_notification:
        st.info(f"ℹ️ Switched to **{st.session_state.selected_subject}** subject from conversation history")
        # Clear the notification flag
        st.session_state.subject_switched_notification = False

    # New Conversation button
    if st.button("New Conversation", key="new_conversation"):
        start_new_conversation(st.session_state.selected_subject)
        st.rerun()

    st.markdown("---")
    
    # --- Chat History Section ---
    # Create columns for the heading and clear button
    hist_col1, hist_col2 = st.columns([3, 3])
    
    with hist_col1:
        st.markdown("### Chat History")
    
    with hist_col2:
        # Add button to clear all conversations (only show if there are conversations)
        conversations = fetch_conversations()
        if conversations:
            if st.button("🗑️ Clear All", key="clear_all_convs", help="Clear all conversation history"):
                delete_all_conversations()
                st.session_state.current_conversation_id = None
                st.session_state.messages = []
                st.rerun()

    # Store conversations in session state
    st.session_state.conversations = conversations

    if not conversations:
        st.write("No conversations yet. Start a new one!")
    else:

        # Display conversations
        for conv in conversations:
            # Create a container for each conversation
            col1, col2 = st.columns([5, 1])

            with col1:
                # Create display text with subject information
                title_display = f"{conv['title'][:25]}..."
                subject_info = f" [{conv.get('subject', 'Unknown')}]" if conv.get('subject') else ""
                button_text = title_display + subject_info
                
                # Enhanced tooltip with subject switching information
                tooltip_text = f"Click to load this conversation from {conv['created_at']}"
                if conv.get('subject'):
                    tooltip_text += f"\nWill switch to subject: {conv['subject']}"
                
                # Make the title clickable to load the conversation
                if st.button(
                    button_text,
                    key=f"load_{conv['id']}",
                    help=tooltip_text
                ):
                    load_conversation(conv['id'])
                    st.rerun()

            with col2:
                # Add delete button for each conversation
                if st.button("🗑️", key=f"delete_{conv['id']}", help="Delete this conversation"):
                    delete_conversation(conv['id'])
                    # If we deleted the current conversation, clear the current state
                    if st.session_state.current_conversation_id == conv['id']:
                        st.session_state.current_conversation_id = None
                        st.session_state.messages = []
                    st.rerun()

    # --- About Section (at the end) ---
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    **EduQuery** is an AI-powered Q&A system that provides answers based on 
    subject-specific knowledge bases. It uses embeddings and 
    semantic search to find the most relevant information.
    """)

# --- Main Chat Interface ---

# Show current conversation title or a placeholder
if st.session_state.current_conversation_id and st.session_state.conversation_title:
    # Allow editing the conversation title
    new_title = st.text_input(
        "Conversation Title",
        value=st.session_state.conversation_title,
        key="edit_conversation_title"
    )
    if new_title != st.session_state.conversation_title and st.session_state.current_conversation_id and new_title is not None:
        # Update the title in the database - ensure we have a valid conversation ID and title
        update_conversation_title(
            str(st.session_state.current_conversation_id), str(new_title))
        st.session_state.conversation_title = new_title

# Display messages in the current conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle missing indices check (after auto-build attempt)
missing_indices = check_missing_indices(subjects, INDICES_FOLDER)

# Only show manual initialization if auto-build didn't handle it
if st.session_state.selected_subject in missing_indices:
    # Check if this subject failed auto-build
    build_results = st.session_state.get("build_results", {})
    auto_build_failed = (
        st.session_state.selected_subject in build_results and 
        not build_results[st.session_state.selected_subject]["success"]
    )
    
    if auto_build_failed:
        st.error(
            f"⚠️ Automatic index building failed for {st.session_state.selected_subject}. "
            "You can try manual initialization below.")
    else:
        st.warning(
            f"Knowledge base for {st.session_state.selected_subject} not found.")
    
    if st.button(f"Initialize {st.session_state.selected_subject} Knowledge Base"):
        with st.spinner(f"Building knowledge base for {st.session_state.selected_subject}..."):
            # Pass necessary paths to the initialization function
            if initialize_subject(st.session_state.selected_subject, DATA_FOLDER, INDICES_FOLDER, MODEL_PATH):
                st.success(
                    f"✅ {st.session_state.selected_subject} knowledge base created!")
                st.rerun()  # Rerun to update UI state
            else:
                st.error(
                    f"❌ Failed to create {st.session_state.selected_subject} knowledge base.")

# Show current conversation context
if st.session_state.current_conversation_id and st.session_state.conversation_title:
    st.markdown(f"**📝 Current Conversation:** {st.session_state.conversation_title} | **📚 Subject:** {st.session_state.selected_subject}")

# Chat input
if prompt := st.chat_input(f"Ask about {st.session_state.selected_subject}..."):
    if not st.session_state.selected_subject:
        st.error("Please select a subject first.")
    elif st.session_state.selected_subject in missing_indices:
        st.error(
            f"Knowledge base for {st.session_state.selected_subject} is not initialized. Please initialize it first using the button above.")
    else:
        # If no conversation is active, create a new one
        if not st.session_state.current_conversation_id:
            start_new_conversation(st.session_state.selected_subject)

        # Append user message to session state
        user_message = {
            "role": "user",
            "content": prompt,
            "timestamp": datetime.now().isoformat()
        }
        st.session_state.messages.append(user_message)

        # Save to database
        if st.session_state.current_conversation_id:
            save_message(
                str(st.session_state.current_conversation_id), 'user', prompt)

        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Process query and get response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            sources = None
            with st.spinner("Thinking..."):
                # Get response from the model
                response_data = process_query(
                    prompt, st.session_state.selected_subject)

                if isinstance(response_data, dict):
                    full_response = response_data.get(
                        'answer', "Sorry, I encountered an issue.")
                    sources = response_data.get('sources')
                else:  # Fallback if response is not a dict
                    full_response = "Sorry, received an unexpected response format."
                    sources = None

                # Save assistant message to database
                if st.session_state.current_conversation_id:
                    save_message(
                        str(st.session_state.current_conversation_id),
                        'assistant',
                        full_response,
                        sources
                    )

                # Display the response
                message_placeholder.markdown(full_response)

        # Append assistant message to session state
        assistant_message = {
            "role": "assistant",
            "content": full_response,
            "timestamp": datetime.now().isoformat(),
            "context_sources": sources
        }
        st.session_state.messages.append(assistant_message)


# Footer
st.markdown("---")
st.markdown("Made By Mihir Panjikar")
