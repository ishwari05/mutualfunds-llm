"""
Streamlit Web Interface for Mutual Fund LLM.

Provides interactive UI for querying the RAG system.
"""

import logging
import yaml
import streamlit as st

from rag.rag_pipeline import create_rag_pipeline
from model.generate import TextGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class StreamlitApp:
    """
    Streamlit-based web interface for Mutual Fund LLM.
    
    Provides:
    - Interactive query interface
    - Document upload and indexing
    - Configuration management
    - Results with source attribution
    
    TODO: Complete implementation
    - Session state management
    - File upload handling
    - Query history
    - Response caching
    - Analytics
    """
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize Streamlit app.
        
        Args:
            config_path (str): Path to config.yaml
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.app_config = self.config.get('app', {}).get('streamlit', {})
        
        logger.info("Initializing StreamlitApp")
        
        # Initialize components
        self.rag_pipeline = None
        self.generator = None
        
        self._setup_page()
        self._initialize_session_state()
    
    def _setup_page(self) -> None:
        """
        Setup Streamlit page configuration.
        
        TODO: Configure page settings
        - Title and icon
        - Layout
        - Theme
        """
        st.set_page_config(
            page_title=self.app_config.get('title', 'Mutual Fund LLM'),
            page_icon=self.app_config.get('page_icon', '📊'),
            layout=self.app_config.get('layout', 'wide'),
            initial_sidebar_state='expanded',
        )
        
        logger.info("Page configuration completed")
    
    def _initialize_session_state(self) -> None:
        """
        Initialize Streamlit session state.
        
        TODO: Setup session variables
        - Query history
        - Cached results
        - User preferences
        """
        if 'query_history' not in st.session_state:
            st.session_state.query_history = []
        
        if 'results' not in st.session_state:
            st.session_state.results = None
        
        logger.debug("Session state initialized")
    
    def run(self) -> None:
        """
        Run the Streamlit app.
        
        TODO: Complete UI implementation
        - Header and navigation
        - Query input
        - Results display
        - Configuration sidebar
        """
        # Header
        st.title(self.app_config.get('title', 'Mutual Fund LLM'))
        st.markdown("---")
        
        # Sidebar
        with st.sidebar:
            st.header("⚙️ Configuration")
            self._render_sidebar()
        
        # Main content
        st.header("🔍 Ask Questions About Mutual Funds")
        
        # Query input
        query = st.text_area(
            "Enter your question:",
            height=100,
            placeholder="E.g., What is the difference between active and passive mutual funds?",
        )
        
        # Query button
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("🚀 Search", use_container_width=True):
                if query:
                    self._process_query(query)
                else:
                    st.warning("Please enter a question")
        
        with col2:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.results = None
                st.rerun()
        
        # Display results
        if st.session_state.results:
            self._display_results(st.session_state.results)
    
    def _render_sidebar(self) -> None:
        """
        Render sidebar configuration options.
        
        TODO: Implement sidebar controls
        - RAG settings
        - Model settings
        - Document upload
        - Query history
        """
        st.subheader("Document Management")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload PDF or text file:",
            type=['pdf', 'txt'],
        )
        
        if uploaded_file:
            if st.button("📥 Index Document", use_container_width=True):
                self._handle_file_upload(uploaded_file)
        
        st.markdown("---")
        
        st.subheader("RAG Settings")
        
        top_k = st.slider(
            "Number of documents to retrieve:",
            min_value=1,
            max_value=10,
            value=5,
        )
        
        similarity_threshold = st.slider(
            "Similarity threshold:",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
        )
        
        st.markdown("---")
        
        st.subheader("Query History")
        if st.session_state.query_history:
            for query in st.session_state.query_history[-5:]:
                if st.button(query[:50], key=query):
                    self._process_query(query)
    
    def _process_query(self, query: str) -> None:
        """
        Process and execute a query.
        
        TODO: Implement query processing
        - Add to history
        - Call RAG pipeline
        - Store results
        - Handle errors
        
        Args:
            query (str): User query
        """
        logger.info(f"Processing query: {query[:50]}...")
        
        try:
            if self.rag_pipeline is None:
                st.error("RAG pipeline not initialized. Please configure in sidebar.")
                return
            
            with st.spinner("🔄 Searching and generating response..."):
                result = self.rag_pipeline.query(query)
            
            st.session_state.results = result
            st.session_state.query_history.append(query)
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            st.error(f"Error: {str(e)}")
    
    def _display_results(self, result: dict) -> None:
        """
        Display query results.
        
        TODO: Implement results rendering
        - Answer display
        - Source attribution
        - Score visualization
        - Export options
        
        Args:
            result (dict): Query result
        """
        st.markdown("---")
        st.header("📋 Results")
        
        # Answer
        st.subheader("Answer")
        st.info(result.get("answer", "No answer generated"))
        
        # Sources
        if "sources" in result and result["sources"]:
            st.subheader("📚 Sources")
            
            for i, source in enumerate(result["sources"], 1):
                with st.expander(f"Source {i} (relevance: {source['score']:.2f})"):
                    st.text(source["text"])
                    if source.get("metadata"):
                        st.caption(f"Metadata: {source['metadata']}")
    
    def _handle_file_upload(self, uploaded_file) -> None:
        """
        Handle document upload and indexing.
        
        TODO: Implement file upload
        - Save file temporarily
        - Index documents
        - Update vector store
        - Show confirmation
        
        Args:
            uploaded_file: Streamlit UploadedFile
        """
        logger.info(f"Handling file upload: {uploaded_file.name}")
        
        try:
            # TODO: Implement file processing and indexing
            st.success(f"✅ Indexed: {uploaded_file.name}")
        except Exception as e:
            logger.error(f"Error indexing file: {e}")
            st.error(f"Error: {str(e)}")


def main():
    """
    Main entry point for Streamlit app.
    
    Usage:
        streamlit run app/streamlit_app.py
    """
    app = StreamlitApp()
    app.run()


if __name__ == '__main__':
    main()
