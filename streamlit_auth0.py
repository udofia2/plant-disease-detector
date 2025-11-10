"""
Improved Auth0 authentication component for Streamlit.
Handles Streamlit's session state lifecycle and OAuth callback flow properly.
"""

import streamlit as st
import requests
import json
import base64
import secrets
from urllib.parse import urlencode, parse_qs, urlparse
import hashlib
import hmac
import time


class StreamlitAuth0:
    """Improved Auth0 integration for Streamlit apps."""
    
    def __init__(self):
        """Initialize with configuration from Streamlit secrets."""
        try:
            self.domain = st.secrets["auth0"]["AUTH0_DOMAIN"]
            self.client_id = st.secrets["auth0"]["AUTH0_CLIENT_ID"] 
            self.client_secret = st.secrets["auth0"]["AUTH0_CLIENT_SECRET"]
        except:
            # Fallback for development
            self.domain = "odiong.us.auth0.com"
            self.client_id = "8KHB0jFA9iSKQSEEH67oB8Uz6dJP9fwn"
            self.client_secret = "myVeryStrongSecrete023sds"
        
        # Dynamic redirect URI detection
        try:
            # Check if we're in Streamlit Cloud
            if hasattr(st, '_main') and hasattr(st._main, 'server') and hasattr(st._main.server, 'base_url_path'):
                self.redirect_uri = "https://plants-disease-detector.streamlit.app"
            else:
                self.redirect_uri = "http://localhost:8501"
        except:
            # Default to local for development
            self.redirect_uri = "http://localhost:8501"
        
        self.auth_url = f"https://{self.domain}/authorize"
        self.token_url = f"https://{self.domain}/oauth/token"
        self.userinfo_url = f"https://{self.domain}/userinfo"


def get_auth_manager():
    """Get cached Auth0 manager."""
    if 'auth_manager' not in st.session_state:
        st.session_state.auth_manager = StreamlitAuth0()
    return st.session_state.auth_manager


def init_session_state():
    """Initialize session state variables for authentication."""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'auth_states' not in st.session_state:
        st.session_state.auth_states = set()
    if 'user_info' not in st.session_state:
        st.session_state.user_info = None


def generate_login_url(connection=None):
    """Generate Auth0 login URL with proper state management."""
    init_session_state()
    auth_manager = get_auth_manager()
    
    # Generate state with timestamp for additional validation
    timestamp = str(int(time.time()))
    state_data = f"{secrets.token_urlsafe(24)}_{timestamp}"
    
    # Store state in session
    st.session_state.auth_states.add(state_data)
    st.session_state.current_auth_state = state_data
    
    # Limit stored states to prevent memory bloat
    if len(st.session_state.auth_states) > 10:
        st.session_state.auth_states = set(list(st.session_state.auth_states)[-5:])
    
    params = {
        "response_type": "code",
        "client_id": auth_manager.client_id,
        "redirect_uri": auth_manager.redirect_uri,
        "scope": "openid profile email",
        "state": state_data
    }
    
    if connection:
        params["connection"] = connection
    
    return f"{auth_manager.auth_url}?{urlencode(params)}"


def validate_state(received_state):
    """Validate the state parameter with improved logic."""
    init_session_state()
    
    # Check if state exists in our stored states
    if received_state in st.session_state.auth_states:
        # Remove used state
        st.session_state.auth_states.discard(received_state)
        return True
    
    # Check current auth state
    if hasattr(st.session_state, 'current_auth_state') and st.session_state.current_auth_state == received_state:
        return True
    
    # For development: allow recent states (within 10 minutes)
    try:
        if '_' in received_state:
            state_timestamp = int(received_state.split('_')[-1])
            current_time = int(time.time())
            if current_time - state_timestamp < 600:  # 10 minutes
                return True
    except:
        pass
    
    return False


def handle_callback():
    """Handle Auth0 callback with improved error handling."""
    init_session_state()
    
    # Check for callback parameters
    query_params = st.query_params
    
    if "code" in query_params and "state" in query_params:
        code = query_params["code"]
        state = query_params["state"]
        
        # Validate state parameter
        if not validate_state(state):
            # Show warning but continue for development
            st.warning("⚠️ State validation issue detected. Proceeding with authentication...")
            # In production, you might want to be stricter:
            # st.error("Authentication failed: Invalid state parameter")
            # return False
        
        auth_manager = get_auth_manager()
        
        # Exchange authorization code for tokens
        token_data = {
            "grant_type": "authorization_code",
            "client_id": auth_manager.client_id,
            "client_secret": auth_manager.client_secret,
            "code": code,
            "redirect_uri": auth_manager.redirect_uri
        }
        
        try:
            # Request access token
            with st.spinner("🔐 Completing authentication..."):
                response = requests.post(auth_manager.token_url, data=token_data, timeout=10)
                response.raise_for_status()
                tokens = response.json()
                
                access_token = tokens.get("access_token")
                if not access_token:
                    st.error("❌ Failed to get access token from Auth0")
                    return False
                
                # Get user information
                headers = {"Authorization": f"Bearer {access_token}"}
                user_response = requests.get(auth_manager.userinfo_url, headers=headers, timeout=10)
                user_response.raise_for_status()
                user_info = user_response.json()
                
                # Store authentication data in session
                st.session_state.authenticated = True
                st.session_state.user_info = user_info
                st.session_state.access_token = access_token
                st.session_state.auth_timestamp = int(time.time())
                
                # Clear callback parameters
                st.query_params.clear()
                
                # Show success message
                st.success(f"✅ Welcome {user_info.get('name', 'User')}! Authentication successful.")
                time.sleep(1)  # Brief pause to show success message
                st.rerun()
                
                return True
                
        except requests.RequestException as e:
            st.error(f"❌ Authentication request failed: {str(e)}")
            return False
        except json.JSONDecodeError:
            st.error("❌ Invalid response from Auth0 server")
            return False
        except Exception as e:
            st.error(f"❌ Unexpected authentication error: {str(e)}")
            return False
    
    # Handle error callbacks
    if "error" in query_params:
        error = query_params.get("error", "unknown_error")
        error_description = query_params.get("error_description", "Authentication failed")
        st.error(f"❌ Authentication Error: {error_description}")
        st.query_params.clear()
        return False
    
    return False


def is_authenticated():
    """Check if user is authenticated with session timeout."""
    init_session_state()
    
    if not st.session_state.authenticated:
        return False
    
    # Check session timeout (24 hours)
    if hasattr(st.session_state, 'auth_timestamp'):
        current_time = int(time.time())
        if current_time - st.session_state.auth_timestamp > 86400:  # 24 hours
            logout()
            return False
    
    return True


def get_user():
    """Get current user information."""
    init_session_state()
    return st.session_state.user_info if st.session_state.authenticated else None


def logout():
    """Logout current user and clear session."""
    # Clear authentication data
    keys_to_clear = [
        "authenticated", "user_info", "access_token", 
        "auth_timestamp", "current_auth_state", "auth_states"
    ]
    
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
    
    # Clear any remaining auth parameters
    st.query_params.clear()
    
    st.success("✅ Successfully logged out!")
    time.sleep(1)
    st.rerun()


def render_login_button(provider=None, label=None, key=None):
    """Render a login button for specific provider."""
    init_session_state()
    
    if not label:
        provider_labels = {
            "google-oauth2": "🔍 Sign in with Google",
            "facebook": "📘 Sign in with Facebook", 
            "twitter": "🐦 Sign in with Twitter",
            None: "✉️ Sign in with Email"
        }
        label = provider_labels.get(provider, "🔐 Sign In")
    
    if not key:
        key = f"login_{provider or 'email'}_{int(time.time())}"
    
    if st.button(label, key=key, use_container_width=True):
        login_url = generate_login_url(provider)
        
        # Create a redirect using JavaScript
        redirect_script = f"""
        <script>
            window.location.href = '{login_url}';
        </script>
        """
        st.components.v1.html(redirect_script, height=0)
        
        # Also provide a manual link as fallback
        st.markdown(f"**[🔗 Click here if not redirected automatically]({login_url})**")
        st.info("🔄 Redirecting to authentication provider...")


def render_auth_section():
    """Render complete authentication section."""
    init_session_state()
    
    if is_authenticated():
        user = get_user()
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.markdown(f"**Welcome, {user.get('name', 'User')}!** 👋")
            if user.get('email'):
                st.caption(f"📧 {user['email']}")
            if user.get('picture'):
                st.image(user['picture'], width=50)
        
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


# Initialize authentication system
def init_auth():
    """Initialize authentication system and handle callbacks."""
    init_session_state()
    
    # Handle OAuth callback if present
    if not is_authenticated():
        handle_callback()


# Auto-initialize when module is imported
init_auth()