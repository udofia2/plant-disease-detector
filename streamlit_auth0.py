"""
Simplified Auth0 authentication component for Streamlit.
Optimized for Streamlit's execution model and deployment constraints.
"""

import streamlit as st
import requests
import json
import base64
import secrets
from urllib.parse import urlencode, parse_qs, urlparse
import hashlib
import hmac


class StreamlitAuth0:
    """Simplified Auth0 integration for Streamlit apps."""
    
    def __init__(self):
        """Initialize with configuration from Streamlit secrets."""
        if not hasattr(st, "secrets") or "auth0" not in st.secrets:
            st.error("Auth0 configuration not found in secrets.")
            st.info("Please configure Auth0 credentials in .streamlit/secrets.toml or Streamlit Cloud settings.")
            st.stop()
            
        try:
            # Get credentials from secrets
            self.domain = st.secrets["auth0"]["AUTH0_DOMAIN"]
            self.client_id = st.secrets["auth0"]["AUTH0_CLIENT_ID"]
            self.client_secret = st.secrets["auth0"]["AUTH0_CLIENT_SECRET"]
            
            # Set redirect URI based on environment
            if "STREAMLIT_PUBLIC_URL" in st.secrets:
                # Production environment (Streamlit Cloud)
                self.redirect_uri = st.secrets["STREAMLIT_PUBLIC_URL"]
            else:
                # Local development
                self.redirect_uri = "http://localhost:8501"
                
            # Remove any trailing slashes
            self.redirect_uri = self.redirect_uri.rstrip('/')
            
            # Set Auth0 endpoints
            self.auth_url = f"https://{self.domain}/authorize"
            self.token_url = f"https://{self.domain}/oauth/token"
            self.userinfo_url = f"https://{self.domain}/userinfo"
            
        except Exception as e:
            st.error(f"Error initializing Auth0: {str(e)}")
            st.info("Please check your Auth0 configuration in secrets.")
            st.stop()

def get_auth_manager():
    """Get cached Auth0 manager."""
    if 'auth_manager' not in st.session_state:
        st.session_state.auth_manager = StreamlitAuth0()
    return st.session_state.auth_manager


def generate_login_url(connection=None):
    """Generate Auth0 login URL."""
    auth_manager = get_auth_manager()
    
    # Generate and store state in session state
    state = secrets.token_urlsafe(32)
    if 'auth_states' not in st.session_state:
        st.session_state.auth_states = set()
    st.session_state.auth_states.add(state)
    
    params = {
        "response_type": "code",
        "client_id": auth_manager.client_id,
        "redirect_uri": auth_manager.redirect_uri,
        "scope": "openid profile email",
        "state": state
    }
    
    if connection:
        params["connection"] = connection
    
    return f"{auth_manager.auth_url}?{urlencode(params)}"

def handle_callback():
    """Handle Auth0 callback and authenticate user."""
    query_params = st.query_params
    
    if "code" in query_params and "state" in query_params:
        code = query_params["code"]
        state = query_params["state"]
        
        # Verify state is in our stored states
        if not hasattr(st.session_state, 'auth_states') or state not in st.session_state.auth_states:
            st.error("Authentication failed: Invalid state")
            return False
            
        # Remove used state
        st.session_state.auth_states.remove(state)
        
        auth_manager = get_auth_manager()
        
        # Exchange code for token
        token_data = {
            "grant_type": "authorization_code",
            "client_id": auth_manager.client_id,
            "client_secret": auth_manager.client_secret,
            "code": code,
            "redirect_uri": auth_manager.redirect_uri
        }
        
        try:
            response = requests.post(auth_manager.token_url, data=token_data)
            response.raise_for_status()
            tokens = response.json()
            
            access_token = tokens.get("access_token")
            if not access_token:
                st.error("Failed to get access token")
                return False
            
            # Get user info
            headers = {"Authorization": f"Bearer {access_token}"}
            user_response = requests.get(auth_manager.userinfo_url, headers=headers)
            user_response.raise_for_status()
            user_info = user_response.json()
            
            # Store in session
            st.session_state.authenticated = True
            st.session_state.user_info = user_info
            st.session_state.access_token = access_token
            
            # Clear URL parameters
            st.query_params.clear()
            st.rerun()
            
            return True
            
        except Exception as e:
            st.error(f"Authentication failed: {str(e)}")
            return False
    
    return False


def is_authenticated():
    """Check if user is authenticated."""
    return st.session_state.get("authenticated", False)


def get_user():
    """Get current user information."""
    return st.session_state.get("user_info")


def logout():
    """Logout current user."""
    # Clear session state
    keys_to_clear = ["authenticated", "user_info", "access_token", "auth_state"]
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()


def render_login_button(provider=None, label=None, key=None):
    """Render a login button for specific provider."""
    if not label:
        provider_labels = {
            "google-oauth2": "🔍 Sign in with Google",
            "facebook": "📘 Sign in with Facebook", 
            "twitter": "🐦 Sign in with Twitter",
            None: "✉️ Sign in with Email"
        }
        label = provider_labels.get(provider, "🔐 Sign In")
    
    if not key:
        key = f"login_{provider or 'email'}"
    
    if st.button(label, key=key, use_container_width=True):
        login_url = generate_login_url(provider)
        st.markdown(f"""
        <script>
            window.open('{login_url}', '_self');
        </script>
        """, unsafe_allow_html=True)
        st.markdown(f"**[Click here to sign in →]({login_url})**")


def render_auth_section():
    """Render complete authentication section."""
    if is_authenticated():
        user = get_user()
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.write(f"**Welcome, {user.get('name', 'User')}!** 👋")
            if user.get('email'):
                st.caption(f"📧 {user['email']}")
        
        with col2:
            if st.button("🚪 Logout", key="logout_btn"):
                logout()
    else:
        st.subheader("🔐 Sign In")
        
        col1, col2 = st.columns(2)
        
        with col1:
            render_login_button("google-oauth2")
            render_login_button("facebook")
        
        with col2:
            render_login_button("twitter")
            render_login_button(None)


def require_auth(func):
    """Decorator to require authentication."""
    def wrapper(*args, **kwargs):
        if is_authenticated():
            return func(*args, **kwargs)
        else:
            st.warning("🔒 Please sign in to access this feature")
            render_auth_section()
            return None
    return wrapper


# Initialize authentication on import
def init_auth():
    """Initialize authentication system."""
    # Handle callback on every page load
    if not is_authenticated():
        handle_callback()


# Auto-initialize
init_auth()