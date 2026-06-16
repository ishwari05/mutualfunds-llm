"""
Application module.

This module contains user-facing applications (Streamlit UI and FastAPI backend).
"""

from app.streamlit_app import StreamlitApp
from app.api import FastAPIApp

__all__ = ["StreamlitApp", "FastAPIApp"]
