"""
Auth0 authentication component for Plant Disease Detector Streamlit app.
Handles OAuth login with Auth0 including Google, Facebook, and Twitter.
"""

import streamlit as st
import requests
import json
import base64
import hashlib
import secrets
from urllib.parse import urlencode, parse_qs, urlparse
import time
import os

class Auth0Manager:
    """Manages Auth0 authentication for Streamlit app."""
    
    def __init__(self, domain, client_id, client_secret, redirect_uri=None):
        """
        Initialize Auth0 manager.
        
        Args:
            domain (str): Auth0 domain
            client_id (str): Auth0 client ID
            client_secret (str): Auth0 client secret
            redirect_uri (str): Redirect URI for OAuth callback
        """
        self.domain = domain
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri or "http://localhost:8501"
        self.auth_url = f"https://{domain}/authorize"
        self.token_url = f"https://{domain}/oauth/token"
        self.userinfo_url = f"https://{domain}/userinfo"
    
    def generate_auth_url(self, state=None, connection=None):
        """
        Generate Auth0 authorization URL.
        
        Args:
            state (str): State parameter for CSRF protection
            connection (str): Specific connection to use (google-oauth2, facebook, twitter)
        
        Returns:
            str: Authorization URL
        """
        if state is None:
            state = secrets.token_urlsafe(32)
        
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": "openid profile email",
            "state": state
        }
        
        if connection:
            params["connection"] = connection
        
        return f"{self.auth_url}?{urlencode(params)}", state
    
    def exchange_code_for_token(self, code):
        """
        Exchange authorization code for access token.
        
        Args:
            code (str): Authorization code from Auth0
        
        Returns:
            dict: Token response or None if failed
        """
        data = {
            "grant_type": "authorization_code",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "code": code,
            "redirect_uri": self.redirect_uri
        }
        
        try:
            response = requests.post(self.token_url, data=data)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            st.error(f"Error exchanging code for token: {e}")
            return None
    
    def get_user_info(self, access_token):
        """
        Get user information using access token.
        
        Args:
            access_token (str): Access token
        
        Returns:
            dict: User information or None if failed
        """
        headers = {"Authorization": f"Bearer {access_token}"}
        
        try:
            response = requests.get(self.userinfo_url, headers=headers)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            st.error(f"Error fetching user info: {e}")
            return None

def init_auth0():
    """Initialize Auth0 configuration from Streamlit secrets."""
    if not hasattr(st, "secrets"):
        st.error("Secrets not found. Please configure .streamlit/secrets.toml")
        st.stop()
        
    required_secrets = ["AUTH0_DOMAIN", "AUTH0_CLIENT_ID", "AUTH0_CLIENT_SECRET"]
    missing_secrets = [secret for secret in required_secrets if secret not in st.secrets]
    
    if missing_secrets:
        st.error(f"Missing required secrets: {', '.join(missing_secrets)}")
        st.info("Please add them to .streamlit/secrets.toml")
        st.stop()
    
    # Determine redirect URI based on environment
    is_cloud = st.runtime.exists() and "HOSTNAME" in os.environ and "share.streamlit.io" in os.environ["HOSTNAME"]
    redirect_uri = "https://plants-disease-detector.streamlit.app" if is_cloud else "http://localhost:8501"
    
    if "REDIRECT_URI" in st.secrets:
        redirect_uri = st.secrets["REDIRECT_URI"]
    
    return Auth0Manager(
        domain=st.secrets["AUTH0_DOMAIN"],
        client_id=st.secrets["AUTH0_CLIENT_ID"],
        client_secret=st.secrets["AUTH0_CLIENT_SECRET"],
        redirect_uri=redirect_uri
    )
    
def render_login_options(auth_manager):
    """
    Render login options with different providers.
    """
    st.markdown("### 🔐 Sign in to access advanced features")
    
    # Initialize auth_states if not exists
    if 'auth_states' not in st.session_state:
        st.session_state.auth_states = set()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Sign in with:**")
        
        # Google login
        if st.button("🔍 Continue with Google", key="google_login", use_container_width=True):
            auth_url, state = auth_manager.generate_auth_url(connection="google-oauth2")
            st.session_state.auth_states.add(state)  # Add to set instead of single state
            st.markdown(f'<meta http-equiv="refresh" content="0; url={auth_url}">', 
                       unsafe_allow_html=True)
            st.write(f"[Click here if not redirected automatically]({auth_url})")
        
        # Facebook login
        if st.button("📘 Continue with Facebook", key="facebook_login", use_container_width=True):
            auth_url, state = auth_manager.generate_auth_url(connection="facebook")
            st.session_state.auth_states.add(state)  # Add to set instead of single state
            st.markdown(f'<meta http-equiv="refresh" content="0; url={auth_url}">', 
                       unsafe_allow_html=True)
            st.write(f"[Click here if not redirected automatically]({auth_url})")
        
        # Twitter login
        if st.button("🐦 Continue with Twitter", key="twitter_login", use_container_width=True):
            auth_url, state = auth_manager.generate_auth_url(connection="twitter")
            st.session_state.auth_states.add(state)  # Add to set instead of single state
            st.markdown(f'<meta http-equiv="refresh" content="0; url={auth_url}">', 
                       unsafe_allow_html=True)
            st.write(f"[Click here if not redirected automatically]({auth_url})")
    
    with col2:
        st.markdown("**Or sign in with email:**")
        
        # Username/Password login
        if st.button("✉️ Continue with Email", key="email_login", use_container_width=True):
            auth_url, state = auth_manager.generate_auth_url()
            st.session_state.auth_states.add(state)  # Add to set instead of single state
            st.markdown(f'<meta http-equiv="refresh" content="0; url={auth_url}">', 
                       unsafe_allow_html=True)
            st.write(f"[Click here if not redirected automatically]({auth_url})")
            
def handle_auth_callback():
    """Handle OAuth callback and extract user information."""
    query_params = st.experimental_get_query_params()
    
    if "code" in query_params and "state" in query_params:
        code = query_params["code"][0]
        state = query_params["state"][0]
        
        # Verify state is in our stored states
        if not hasattr(st.session_state, 'auth_states') or state not in st.session_state.auth_states:
            st.error("Invalid state parameter. Please try logging in again.")
            return None
            
        # Remove used state
        st.session_state.auth_states.remove(state)
        
        auth_manager = init_auth0()
        
        # Exchange code for token
        token_response = auth_manager.exchange_code_for_token(code)
        if not token_response:
            return None
        
        access_token = token_response.get("access_token")
        if not access_token:
            st.error("Failed to get access token")
            return None
        
        # Get user information
        user_info = auth_manager.get_user_info(access_token)
        if user_info:
            # Store user info in session
            st.session_state.user_info = user_info
            st.session_state.authenticated = True
            st.session_state.access_token = access_token
            
            # Clear query parameters
            st.experimental_set_query_params()
            
            return user_info
    
    return None


def render_user_profile(user_info):
    """
    Render user profile information.
    
    Args:
        user_info (dict): User information from Auth0
    """
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown(f"**Welcome, {user_info.get('name', 'User')}!** 👋")
        if user_info.get('email'):
            st.caption(f"📧 {user_info['email']}")
    
    with col2:
        if st.button("🚪 Logout", key="logout"):
            # Clear session state
            for key in ['user_info', 'authenticated', 'access_token', 'auth_state']:
                if key in st.session_state:
                    del st.session_state[key]
            st.experimental_rerun()


def is_authenticated():
    """Check if user is authenticated."""
    return st.session_state.get("authenticated", False)


def get_user_info():
    """Get current user information."""
    return st.session_state.get("user_info", None)


def require_auth(func):
    """Decorator to require authentication for a function."""
    def wrapper(*args, **kwargs):
        if is_authenticated():
            return func(*args, **kwargs)
        else:
            st.warning("🔒 Please sign in to access this feature")
            auth_manager = init_auth0()
            render_login_options(auth_manager)
            return None
    return wrapper