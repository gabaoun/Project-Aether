import argparse
import asyncio
import io
import sys
from pathlib import Path

# Add project root to Python path so we can import src
sys.path.append(str(Path(__file__).parent.parent))

from src.config.settings import settings
from src.pipeline.ingestion import IngestionWorkflow
from src.utils.logger import logger


async def main(dry_run: bool = False):
    logger.info("Starting Portfolio Ingestion Workflow...")
    
    portfolio_dir = Path(settings.data_dir) / "portfolio"
    
    if not portfolio_dir.exists():
        logger.error(f"Portfolio directory not found: {portfolio_dir}")
        logger.error("Please create it and add your candidate profile documents.")
        sys.exit(1)
        
    workflow = IngestionWorkflow(timeout=300, dry_run=dry_run)
    
    try:
        # Pass input_dir to the StartEvent for load_documents
        result = await workflow.run(input_dir=str(portfolio_dir))
        if dry_run:
            for i, node in enumerate(result, 1):
                print(f"--- chunk {i}/{len(result)} | {node.metadata.get('file_name', 'unknown')} ---")
                print(node.get_content(), end="\n\n")
            print(f"Dry run: {len(result)} chunks, nothing was written.")
            return
        logger.info("Ingestion complete. Portfolio documents are now in Chroma Cloud.")
    except Exception as e:  # noqa: BLE001 - CLI entry point: log and exit cleanly on any failure
        logger.error(f"Ingestion failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the portfolio index in Chroma Cloud.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the final masked chunks and write nothing."
    )
    args = parser.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a legacy code page
    asyncio.run(main(dry_run=args.dry_run))
