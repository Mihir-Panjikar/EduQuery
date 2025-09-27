"""
Admin authentication module for EduQuery.
Handles secure login and session management for admin users.
"""

import streamlit as st
import hashlib
import hmac
import os
from typing import Dict


def get_admin_credentials() -> Dict[str, str]:
    """Get admin credentials from Streamlit secrets or environment variables."""
    try:
        # Try Streamlit secrets first (for cloud deployment)
        return {
            "username": st.secrets["admin"]["username"],
            "password": st.secrets["admin"]["password"]
        }
    except (KeyError, FileNotFoundError):
        # Fall back to environment variables (for local development)
        return {
            "username": os.getenv("ADMIN_USERNAME", "admin"),
            "password": os.getenv("ADMIN_PASSWORD", "admin123")
        }


def hash_password(password: str) -> str:
    """Hash password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, hashed: str) -> bool:
    """Verify password against hash."""
    return hmac.compare_digest(hash_password(password), hashed)


def check_admin_credentials(username: str, password: str) -> bool:
    """Check if provided credentials match admin credentials."""
    credentials = get_admin_credentials()
    
    # Check username
    if username != credentials["username"]:
        return False
    
    # For security, we'll hash the stored password too
    stored_password_hash = hash_password(credentials["password"])
    provided_password_hash = hash_password(password)
    
    return hmac.compare_digest(stored_password_hash, provided_password_hash)


def require_admin_auth() -> bool:
    """
    Require admin authentication. Returns True if authenticated, False otherwise.
    Shows login form if not authenticated.
    """
    # Check if already authenticated
    if st.session_state.get("admin_authenticated", False):
        return True
    
    st.markdown("## 🔐 Admin Authentication Required")
    st.markdown("Please enter admin credentials to access the data management panel.")
    
    with st.form("admin_login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Login")
        
        if submit:
            if check_admin_credentials(username, password):
                st.session_state.admin_authenticated = True
                st.success("✅ Authentication successful!")
                st.rerun()
            else:
                st.error("❌ Invalid credentials. Please try again.")
                return False
    
    return False


def logout_admin():
    """Logout admin user."""
    if "admin_authenticated" in st.session_state:
        del st.session_state.admin_authenticated
    st.success("Logged out successfully!")
    st.rerun()


def show_admin_status():
    """Show current admin authentication status."""
    if st.session_state.get("admin_authenticated", False):
        col1, col2 = st.columns([3, 1])
        with col1:
            st.success("🔐 Authenticated as Admin")
        with col2:
            if st.button("Logout", key="admin_logout"):
                logout_admin()
        return True
    else:
        st.info("Not authenticated as admin")
        return False