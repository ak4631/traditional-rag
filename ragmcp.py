# rag_mcp.py

from mcp.server.fastmcp import FastMCP
import httpx

mcp = FastMCP("traditional-rag")


@mcp.tool()
async def rag_search(query: str) -> str:
    """
    Performs a RAG search based on the provided query string.
    
    Args:
        query: The search query.
    Returns:
        The search results as a string.
    """
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                "http://localhost:8000/search",
                json={"query": query}
            )
            response.raise_for_status()
            data = response.json()
            return str(data)
    except httpx.HTTPError as e:
        raise Exception(f"Error connecting to search service: {str(e)}")
    except Exception as e:
        raise Exception(f"An unexpected error occurred: {str(e)}")


@mcp.resource("config://app")
def get_config():
    return {
        "name": "traditional-rag"
    }

if __name__ == "__main__":
    mcp.run()