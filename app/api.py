"""
FastAPI Backend for Mutual Fund LLM.

Provides REST API for programmatic access to the RAG system.
"""

import logging
from typing import List, Optional, Dict
import yaml
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

from rag.rag_pipeline import create_rag_pipeline
from model.generate import TextGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================

class QueryRequest(BaseModel):
    """Query request model."""
    query: str = Field(..., min_length=1, max_length=1000, description="User query")
    top_k: int = Field(5, ge=1, le=10, description="Number of documents to retrieve")
    return_sources: bool = Field(True, description="Whether to return source documents")


class QueryResponse(BaseModel):
    """Query response model."""
    answer: str = Field(..., description="Generated answer")
    sources: List[Dict] = Field(default_factory=list, description="Source documents")
    context: str = Field(..., description="Combined context used for generation")


class DocumentRequest(BaseModel):
    """Document indexing request model."""
    document_id: str = Field(..., description="Unique document identifier")
    text: str = Field(..., description="Document text content")
    metadata: Dict = Field(default_factory=dict, description="Document metadata")


class ConfigUpdate(BaseModel):
    """Configuration update model."""
    settings: Dict = Field(..., description="Settings to update")


# ============================================================================
# FastAPI Application
# ============================================================================

class FastAPIApp:
    """
    FastAPI-based REST API for Mutual Fund LLM.
    
    Endpoints:
    - POST /query - Query the RAG system
    - POST /documents/upload - Upload and index documents
    - GET /health - Health check
    - POST /config/update - Update configuration
    
    TODO: Complete implementation
    - Error handling
    - Rate limiting
    - Authentication
    - Logging
    - Monitoring
    """
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize FastAPI application.
        
        Args:
            config_path (str): Path to config.yaml
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.app_config = self.config.get('app', {}).get('fastapi', {})
        
        logger.info("Initializing FastAPI app")
        
        # Create FastAPI app
        self.app = FastAPI(
            title=self.app_config.get('title', 'Mutual Fund LLM API'),
            version=self.app_config.get('version', '1.0.0'),
            description='REST API for Mutual Fund LLM with RAG',
        )
        
        # Add CORS middleware
        self._add_middleware()
        
        # Initialize components
        self.rag_pipeline = None
        self.generator = None
        
        # Setup routes
        self._setup_routes()
        
        logger.info("FastAPI app initialized")
    
    def _add_middleware(self) -> None:
        """Add middleware to FastAPI app."""
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=['*'],
            allow_credentials=True,
            allow_methods=['*'],
            allow_headers=['*'],
        )
        logger.info("CORS middleware added")
    
    def _setup_routes(self) -> None:
        """Setup API routes."""
        
        @self.app.get('/health', tags=['System'])
        def health_check():
            """Health check endpoint."""
            logger.debug("Health check")
            return {'status': 'healthy', 'version': self.app_config.get('version')}
        
        @self.app.post('/query', response_model=QueryResponse, tags=['Query'])
        def query_endpoint(request: QueryRequest):
            """
            Query the RAG system.
            
            TODO: Implement query endpoint
            - Validate request
            - Call RAG pipeline
            - Return formatted response
            - Handle errors
            """
            logger.info(f"Query endpoint called: {request.query[:50]}...")
            
            try:
                if self.rag_pipeline is None:
                    raise HTTPException(
                        status_code=500,
                        detail="RAG pipeline not initialized"
                    )
                
                result = self.rag_pipeline.query(
                    query=request.query,
                    return_sources=request.return_sources,
                )
                
                return QueryResponse(**result)
                
            except Exception as e:
                logger.error(f"Error in query endpoint: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post('/documents/upload', tags=['Documents'])
        def upload_documents(file: UploadFile = File(...)):
            """
            Upload and index documents.
            
            TODO: Implement document upload
            - Save uploaded file
            - Process and chunk
            - Embed and index
            - Return confirmation
            """
            logger.info(f"Document upload: {file.filename}")
            
            try:
                # TODO: Implement file handling and indexing
                return {
                    "status": "success",
                    "filename": file.filename,
                    "message": "Document uploaded and indexed successfully"
                }
            except Exception as e:
                logger.error(f"Error uploading document: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post('/documents/index', tags=['Documents'])
        def index_directory(directory: str):
            """
            Index all documents in a directory.
            
            Args:
                directory (str): Directory path
            
            Returns:
                Dict with indexing results
            """
            logger.info(f"Indexing directory: {directory}")
            
            try:
                if self.rag_pipeline is None:
                    raise HTTPException(
                        status_code=500,
                        detail="RAG pipeline not initialized"
                    )
                
                num_chunks = self.rag_pipeline.index_documents(directory)
                
                return {
                    "status": "success",
                    "directory": directory,
                    "chunks_indexed": num_chunks,
                }
            except Exception as e:
                logger.error(f"Error indexing directory: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post('/config/update', tags=['Configuration'])
        def update_config(update: ConfigUpdate):
            """
            Update configuration settings.
            
            TODO: Implement configuration update
            - Validate settings
            - Update config
            - Reinitialize components if needed
            
            Args:
                update (ConfigUpdate): Configuration updates
            
            Returns:
                Dict with update status
            """
            logger.info(f"Configuration update requested")
            
            try:
                # TODO: Implement config update
                return {
                    "status": "success",
                    "message": "Configuration updated",
                    "settings": update.settings,
                }
            except Exception as e:
                logger.error(f"Error updating configuration: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get('/docs', tags=['System'])
        def docs():
            """API documentation."""
            return {'message': 'See /docs for interactive API documentation'}
    
    def initialize(self) -> None:
        """
        Initialize RAG pipeline and generator.
        
        Should be called before serving requests.
        """
        logger.info("Initializing RAG pipeline and generator")
        
        try:
            self.rag_pipeline = create_rag_pipeline('config.yaml')
            # TODO: Load generator if available
            logger.info("RAG pipeline initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing pipeline: {e}")
            raise


def create_app(config_path: str = 'config.yaml') -> FastAPI:
    """
    Factory function to create FastAPI app.
    
    Args:
        config_path (str): Path to config.yaml
    
    Returns:
        FastAPI: Configured FastAPI application
    """
    api_app = FastAPIApp(config_path)
    api_app.initialize()
    return api_app.app


# For uvicorn server
app = create_app()


def main():
    """
    Main entry point for FastAPI server.
    
    Usage:
        uvicorn app.api:app --host 0.0.0.0 --port 8001 --reload
    """
    import uvicorn
    
    uvicorn.run(
        app,
        host='0.0.0.0',
        port=8001,
        reload=True,
    )


if __name__ == '__main__':
    main()
