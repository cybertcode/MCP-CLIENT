"""
MCP Client - Cliente para conectar con servidores MCP (Model Context Protocol)
Este módulo permite la conexión con múltiples servidores MCP para obtener herramientas
que pueden ser utilizadas por agentes de LangGraph.
"""

import os
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END

# Cargar variables de entorno desde archivo .env
load_dotenv()

# =============================================================================
# CONFIGURACIÓN DE SERVIDORES MCP
# =============================================================================
# MultiServerMCPClient permite conectar a múltiples servidores MCP simultáneamente
# Cada servidor puede exponer diferentes herramientas (tools) que el agente puede usar

client = MultiServerMCPClient(
    {
        # Servidor de Supabase - Proporciona herramientas para interactuar con la base de datos
        "db-server": {
            "transport": "stdio",  # Comunicación via entrada/salida estándar
            "command": "npx",
            "args": [
                "-y","@supabase/mcp-server-supabase",f"--project-ref={os.getenv('SUPABASE_PROJECT_ID')}",
            ],
            "env": {
                "SUPABASE_ACCESS_TOKEN": os.getenv("SUPABASE_ACCESS_TOKEN")
            }
        },
        # Servidor personalizado - Conecta via HTTP (debe estar corriendo en localhost:8000)
        "my-server": {
            "transport": "streamable_http",  # Comunicación via HTTP streaming
            "url": "http://localhost:8000/mcp",
        }
    }
)

# =============================================================================
# OBTENCIÓN DE HERRAMIENTAS (TOOLS)
# =============================================================================
# Obtener todas las herramientas disponibles de los servidores MCP conectados
tools = asyncio.run(client.get_tools())

# Variables para almacenar herramientas específicas que usaremos
execute_sql_tool = None  # Herramienta para ejecutar consultas SQL
send_email_tool = None   # Herramienta para enviar correos electrónicos

# Filtrar y guardar las herramientas específicas que necesitamos
# print("Loaded tools:", tools)
for tool in tools:
    if tool.name == "execute_sql":
        execute_sql_tool = tool
    elif tool.name == "send_email":
        send_email_tool = tool

# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================
async def main():
    """
    Función principal asíncrona donde se implementará la lógica del agente.
    TODO: Implementar el agente con LangGraph usando las herramientas MCP.
    """
    print("Running app...")

# Punto de entrada del programa
if __name__ == "__main__":
    asyncio.run(main())
