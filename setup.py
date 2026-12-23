from setuptools import find_packages, setup

# requirements.txt has the pinned versions, the optional stages and the test tools.
setup(
    name="project-aether",
    version="0.1.0",
    author="Gabriel (Gabaoun) Penha",
    description="RAG API built with LlamaIndex Workflows and FastAPI",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.11",
    install_requires=[
        "fastapi",
        "groq",
        "httpx",
        "llama-index-core",
        "numpy",
        "pydantic>=2.0",
        "pydantic-settings",
        "tenacity",
        "tiktoken",
        "uvicorn",
    ],
    extras_require={
        "langchain": ["langchain-core", "langchain-groq"],
        "neo4j": ["llama-index-graph-stores-neo4j", "llama-index-llms-groq"],
        "reranker": ["llama-index-postprocessor-flag-embedding-reranker", "FlagEmbedding"],
    },
)
