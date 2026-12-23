import argparse
import asyncio

import uvicorn
from llama_index.core import set_global_handler

from src.config.settings import settings
from src.pipeline.retrieval import RetrievalWorkflow, StreamingStatusEvent
from src.services.local_index import LocalIndex
from src.utils.logger import logger

# Optional Observability
try:
    set_global_handler("arize_phoenix", endpoint=settings.phoenix_collector_endpoint)
    logger.info(f"Observability enabled at {settings.phoenix_collector_endpoint}")
except ImportError:
    logger.info("Arize Phoenix callback not installed. Skipping observability.")

async def run_cli():
    """Runs the project in interactive CLI mode."""
    retrieval_wf = RetrievalWorkflow(index=LocalIndex())
    
    while True:
        try:
            query = input("\nEnter query (or 'exit'): ")
            if query.lower() == 'exit':
                break
                
            handler = retrieval_wf.run(query=query)
            
            async for event in handler.stream_events():
                if isinstance(event, StreamingStatusEvent):
                    print(f"⏳ {event.status}")
                    
            result = await handler
            
            print("\n--- Answer ---")
            if result.get("from_cache"):
                print("[CACHED]")
            print(result["answer"])
            print("\n--- Sources ---")
            for name in dict.fromkeys(n.metadata.get('file_name', 'Unknown') for n in result.get("source_nodes", [])):
                print(f"- {name}")
        except (KeyboardInterrupt, EOFError):
            break
        except Exception as e:  # noqa: BLE001 - boundary catch, must degrade gracefully rather than crash the pipeline
            logger.error(f"Error: {e}")

def run_api():
    """Runs the project as a FastAPI server."""
    logger.info("Starting Project Aether API...")
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project Aether: RAG Engine")
    parser.add_argument("--api", action="store_true", help="Run in API mode")
    args = parser.parse_args()
    
    if args.api:
        run_api()
    else:
        asyncio.run(run_cli())
