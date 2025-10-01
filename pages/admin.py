"""
Admin panel page for EduQuery data management.
Provides secure interface for uploading, organizing, and deleting data files.
"""

import streamlit as st
import os
from modules.admin_auth import require_admin_auth, show_admin_status
from modules.data_manager import (
    get_data_folder, get_available_subjects, get_subject_files,
    create_subject_folder, delete_file, delete_subject_folder,
    save_uploaded_file, is_supported_file, get_supported_file_types,
    get_storage_stats, initialize_change_tracking, get_pending_changes,
    clear_pending_changes, check_index_status, rebuild_subject_index,
    get_indices_folder, get_model_path, delete_subject_indices
)

# Configure admin page
st.set_page_config(
    page_title="Admin Panel - EduQuery",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply dark mode CSS styling for admin panel
st.markdown("""
<style>
    /* Admin panel specific dark mode styling */
    .admin-header {
        background: linear-gradient(90deg, #00d4aa, #00b894);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        color: #0e1117;
        text-align: center;
        font-weight: bold;
    }
    
    .metric-card {
        background-color: #262730;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #444;
        text-align: center;
    }
    
    .file-item {
        background-color: #262730;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        border-left: 3px solid #00d4aa;
    }
    
    .subject-header {
        background-color: #1e1e2e;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
        border: 1px solid #00d4aa;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #262730;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #262730;
        color: #fafafa;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #00d4aa;
        color: #0e1117;
    }
    
    /* Upload area styling */
    .upload-area {
        background-color: #262730;
        border: 2px dashed #00d4aa;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


def show_storage_overview():
    """Show storage statistics and overview."""
    st.subheader("📊 Storage Overview")
    
    data_folder = get_data_folder()
    stats = get_storage_stats(data_folder)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Size", stats["size_str"])
    with col2:
        st.metric("Total Files", stats["file_count"])
    with col3:
        st.metric("Subjects", stats["subject_count"])
    with col4:
        st.metric("Data Folder", data_folder)


def show_subject_management():
    """Show subject management interface."""
    st.subheader("📁 Subject Management")
    
    data_folder = get_data_folder()
    subjects = get_available_subjects(data_folder)
    
    # Create new subject
    with st.expander("➕ Create New Subject"):
        new_subject = st.text_input(
            "Subject Name",
            help="Enter a name for the new subject (e.g., 'Machine Learning', 'Database Systems')"
        )
        
        if st.button("Create Subject", key="create_subject"):
            if new_subject:
                if new_subject in subjects:
                    st.error(f"Subject '{new_subject}' already exists!")
                else:
                    if create_subject_folder(data_folder, new_subject):
                        st.success(f"✅ Created subject: {new_subject}")
                        st.rerun()
                    else:
                        st.error(f"Failed to create subject: {new_subject}")
            else:
                st.error("Please enter a subject name")
    
    # Show existing subjects
    if subjects:
        st.markdown("### Existing Subjects")
        for subject in subjects:
            files = get_subject_files(data_folder, subject)
            
            with st.expander(f"📚 **{subject}** ({len(files)} files)"):
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    if files:
                        for file_info in files:
                            st.write(f"📄 {file_info['name']} ({file_info['size_str']})")
                    else:
                        st.write("*No files in this subject*")
                
                with col2:
                    if st.button("🗑️ Delete Subject", key=f"delete_subject_{subject}"):
                        if delete_subject_folder(data_folder, subject):
                            st.success(f"Deleted subject: {subject}")
                            st.rerun()
                        else:
                            st.error(f"Failed to delete subject: {subject}")
    else:
        st.info("No subjects found. Create a new subject to get started.")


def show_file_upload():
    """Show file upload interface."""
    st.subheader("📤 Upload Files")
    
    data_folder = get_data_folder()
    subjects = get_available_subjects(data_folder)
    
    if not subjects:
        st.warning("Please create at least one subject before uploading files.")
        return
    
    # Subject selection
    selected_subject = st.selectbox(
        "Select Subject",
        subjects,
        help="Choose the subject to upload files to"
    )
    
    # File upload
    supported_types = get_supported_file_types()
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=[ext[1:] for ext in supported_types],  # Remove the dot
        accept_multiple_files=True,
        help=f"Supported formats: {', '.join(supported_types)}"
    )
    
    if uploaded_files:
        st.write(f"📋 **Files to upload to '{selected_subject}':**")
        
        valid_files = []
        invalid_files = []
        
        for file in uploaded_files:
            if is_supported_file(file.name):
                valid_files.append(file)
                st.write(f"✅ {file.name} ({file.size / 1024:.1f} KB)")
            else:
                invalid_files.append(file)
                st.write(f"❌ {file.name} (unsupported format)")
        
        if invalid_files:
            st.warning(f"⚠️ {len(invalid_files)} files have unsupported formats and will be skipped.")
        
        if valid_files and st.button("Upload Files", key="upload_files"):
            success_count = 0
            error_count = 0
            duplicate_count = 0
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, file in enumerate(valid_files):
                status_text.text(f"Uploading {file.name}...")
                
                # Reset file pointer
                file.seek(0)
                
                if save_uploaded_file(file, data_folder, selected_subject):
                    success_count += 1
                else:
                    # Check if it's a duplicate
                    subject_path = os.path.join(data_folder, selected_subject)
                    file_path = os.path.join(subject_path, file.name)
                    if os.path.exists(file_path):
                        duplicate_count += 1
                    else:
                        error_count += 1
                
                progress_bar.progress((i + 1) / len(valid_files))
            
            status_text.empty()
            progress_bar.empty()
            
            # Show results
            if success_count > 0:
                st.success(f"✅ Successfully uploaded {success_count} files")
            if duplicate_count > 0:
                st.warning(f"⚠️ {duplicate_count} files already exist and were skipped")
            if error_count > 0:
                st.error(f"❌ Failed to upload {error_count} files")
            
            if success_count > 0:
                st.rerun()


def show_file_management():
    """Show file management interface."""
    st.subheader("🗂️ File Management")
    
    data_folder = get_data_folder()
    subjects = get_available_subjects(data_folder)
    
    if not subjects:
        st.info("No subjects available.")
        return
    
    selected_subject = st.selectbox(
        "Select Subject for File Management",
        subjects,
        key="file_mgmt_subject"
    )
    
    if selected_subject:
        files = get_subject_files(data_folder, selected_subject)
        
        if files:
            st.write(f"📁 **Files in '{selected_subject}':**")
            
            for file_info in files:
                col1, col2, col3 = st.columns([3, 1, 1])
                
                with col1:
                    st.write(f"📄 **{file_info['name']}**")
                    st.write(f"Size: {file_info['size_str']} | Type: {file_info['extension']}")
                
                with col2:
                    # Download button (if needed in future)
                    st.write("")  # Placeholder
                
                with col3:
                    if st.button("🗑️", key=f"delete_{file_info['full_path']}", help="Delete file"):
                        if delete_file(file_info['full_path'], selected_subject):
                            st.success(f"Deleted: {file_info['name']}")
                            st.rerun()
                        else:
                            st.error(f"Failed to delete: {file_info['name']}")
                
                st.divider()
        else:
            st.info(f"No files found in '{selected_subject}'")


def show_knowledge_base_status():
    """Show knowledge base initialization status."""
    st.subheader("🧠 Knowledge Base Status")
    
    data_folder = get_data_folder()
    subjects = get_available_subjects(data_folder)
    
    if not subjects:
        st.info("No subjects available.")
        return
    
    st.write("Status of knowledge base initialization for each subject:")
    
    for subject in subjects:
        index_status = check_index_status(subject)
        
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.write(f"📚 **{subject}**")
            if index_status["last_updated"]:
                from datetime import datetime
                try:
                    last_update = datetime.fromisoformat(index_status["last_updated"])
                    st.caption(f"Last updated: {last_update.strftime('%Y-%m-%d %H:%M')}")
                except Exception:
                    pass
        
        with col2:
            if index_status["needs_rebuild"]:
                st.warning("🔄 Needs Rebuild")
            elif index_status["exists"]:
                status = "✅ Initialized"
                if index_status["has_bm25"]:
                    status += " + BM25"
                st.success(status)
            else:
                st.error("❌ Not initialized")
        
        with col3:
            indices_folder = get_indices_folder()
            subject_indices_path = os.path.join(indices_folder, subject)
            
            if os.path.exists(subject_indices_path):
                if st.button("🗑️ Reset", key=f"reset_kb_{subject}", help="Delete knowledge base"):
                    try:
                        if delete_subject_indices(subject):
                            st.success(f"Reset knowledge base for {subject}")
                            st.rerun()
                        else:
                            st.error(f"Failed to reset {subject}")
                    except Exception as e:
                        st.error(f"Failed to reset: {e}")
            else:
                st.write("—")


def show_pending_changes_panel():
    """Show pending changes and save functionality."""
    pending_changes = get_pending_changes()
    
    if pending_changes:
        st.warning(f"⚠️ **Pending Changes Detected!** {len(pending_changes)} subject(s) need index rebuilding.")
        
        # Show which subjects have pending changes
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.write("**Subjects with pending changes:**")
            for subject in sorted(pending_changes):
                index_status = check_index_status(subject)
                if index_status["exists"]:
                    st.write(f"🔄 **{subject}** - Index needs updating")
                else:
                    st.write(f"❌ **{subject}** - No index found (new subject)")
        
        with col2:
            st.write("**Actions:**")
            if st.button("💾 Save Changes", key="save_all_changes", help="Rebuild indices for all changed subjects"):
                show_save_changes_progress(pending_changes)
            
            if st.button("🚫 Discard Changes", key="discard_changes", help="Clear pending changes without rebuilding"):
                clear_pending_changes()
                st.success("✅ Pending changes discarded.")
                st.rerun()
    else:
        st.success("✅ All indices are up to date!")


def show_save_changes_progress(subjects_to_rebuild):
    """Show progress while rebuilding indices for changed subjects."""
    data_folder = get_data_folder()
    indices_folder = get_indices_folder()
    model_path = get_model_path()
    
    st.write("### 🔄 Rebuilding Indices...")
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    success_count = 0
    error_count = 0
    
    for i, subject in enumerate(subjects_to_rebuild):
        status_text.text(f"Rebuilding index for: {subject}")
        
        try:
            if rebuild_subject_index(subject, data_folder, indices_folder, model_path):
                success_count += 1
                st.success(f"✅ Successfully rebuilt index for: {subject}")
            else:
                error_count += 1
                st.error(f"❌ Failed to rebuild index for: {subject}")
        except Exception as e:
            error_count += 1
            st.error(f"❌ Error rebuilding {subject}: {str(e)}")
        
        progress_bar.progress((i + 1) / len(subjects_to_rebuild))
    
    status_text.empty()
    progress_bar.empty()
    
    # Show final results
    if success_count > 0:
        st.success(f"🎉 Successfully rebuilt {success_count} indices!")
    if error_count > 0:
        st.error(f"⚠️ Failed to rebuild {error_count} indices.")
    
    # Clear pending changes after processing
    clear_pending_changes()
    
    if success_count > 0:
        st.balloons()
        st.rerun()


def show_admin_panel():
    """Main admin panel interface."""
    st.title("🔧 EduQuery Admin Panel")
    
    # Check authentication
    if not require_admin_auth():
        return
    
    # Show admin status
    show_admin_status()
    
    # Dark mode admin header
    st.markdown("""
    <div class="admin-header">
        <h1>🔧 EduQuery Admin Panel</h1>
        <p>Manage your educational content and system settings</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize change tracking
    initialize_change_tracking()
    
    # Show pending changes and save functionality
    show_pending_changes_panel()
    
    # Main admin interface
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "📁 Subjects", 
        "📤 Upload", 
        "🗂️ Files", 
        "🧠 Knowledge Base"
    ])
    
    with tab1:
        show_storage_overview()
        
        st.markdown("### ℹ️ Admin Panel Guide")
        st.markdown("""
        - **Overview**: Monitor storage usage and system status
        - **Subjects**: Create and manage subject folders
        - **Upload**: Add new documents to subjects
        - **Files**: Browse and delete individual files
        - **Knowledge Base**: Monitor and reset AI indices
        
        **Supported File Types**: PDF, DOCX, PPTX, PPT
        """)
    
    with tab2:
        show_subject_management()
    
    with tab3:
        show_file_upload()
    
    with tab4:
        show_file_management()
    
    with tab5:
        show_knowledge_base_status()


if __name__ == "__main__":
    show_admin_panel()