"""
MCP Client - Cliente para conectar con servidores MCP (Model Context Protocol)
Este módulo permite la conexión con múltiples servidores MCP para obtener herramientas
que pueden ser utilizadas por agentes de LangGraph.
"""

import os
import asyncio
from typing import Literal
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
# DEFINICIÓN DEL ESTADO Y MODELOS DE SALIDA
# =============================================================================

class AgentState(BaseModel):
    """Estado del agente que se comparte entre todos los nodos del grafo."""
    user_message: str                    # Mensaje del usuario
    client_name: str | None = None       # Nombre del cliente (opcional)
    client_email: str | None = None      # Email del cliente (opcional)
    agent_response: str = ""             # Respuesta generada por el agente
    action: str | None = None            # Acción detectada a ejecutar

# Modelos de salida estructurada para el LLM
class DetectActionOutput(BaseModel):
    """Modelo para la detección de la acción del usuario."""
    action: str

class ClientDataOutput(BaseModel):
    """Modelo para extraer datos del cliente."""
    client_name: str
    client_email: str

class GenerateEmailOutput(BaseModel):
    """Modelo para generar el contenido del email."""
    subject: str
    body: str

# =============================================================================
# DEFINICIÓN DEL GRAFO DE LANGGRAPH
# =============================================================================

graph = StateGraph(AgentState)

# -----------------------------------------------------------------------------
# NODOS DEL GRAFO (pendientes de implementar)
# -----------------------------------------------------------------------------

async def detect_action_node(state: AgentState) -> AgentState:
    """Nodo que detecta la intención/acción del mensaje del usuario."""
    ...

async def route_action(state: AgentState) -> Literal["handle_greeting_node", "get_client_info_node"]:
    """Router que decide el siguiente nodo basado en la acción detectada."""
    ...

async def handle_greeting_node(state: AgentState) -> AgentState:
    """Nodo que maneja saludos y respuestas generales."""
    ...

async def get_client_info_node(state: AgentState) -> AgentState:
    """Nodo que obtiene información del cliente desde la base de datos."""
    ...

async def route_validate_client_info(state: AgentState) -> Literal["show_products_node", "__end__"]:
    """Router que valida si se encontró información del cliente."""
    ...

async def show_products_node(state: AgentState) -> AgentState:
    """Nodo que muestra los productos disponibles al cliente."""
    ...

# -----------------------------------------------------------------------------
# REGISTRO DE NODOS EN EL GRAFO
# -----------------------------------------------------------------------------

graph.add_node(detect_action_node)
graph.add_node(handle_greeting_node)
graph.add_node(get_client_info_node)
graph.add_node(show_products_node)

# -----------------------------------------------------------------------------
# DEFINICIÓN DE EDGES (CONEXIONES ENTRE NODOS)
# -----------------------------------------------------------------------------

# Inicio -> Detectar acción
graph.add_edge(START, "detect_action_node")

# Después de detectar acción, router decide siguiente nodo
graph.add_conditional_edges(
    "detect_action_node",
    route_action,
    {
        "handle_greeting_node": "handle_greeting_node",
        "get_client_info_node": "get_client_info_node"
    }
)

# Saludo -> Fin
graph.add_edge("handle_greeting_node", END)

# Después de obtener info del cliente, validar y decidir
graph.add_conditional_edges(
    "get_client_info_node",
    route_validate_client_info,
    {
        "show_products_node": "show_products_node",
        "__end__": END
    }
)

# Mostrar productos -> Fin
graph.add_edge("show_products_node", END)

# -----------------------------------------------------------------------------
# COMPILACIÓN DEL GRAFO
# -----------------------------------------------------------------------------

graph_compiled = graph.compile()
# Generar imagen del grafo para visualización
_ = graph_compiled.get_graph().draw_mermaid_png(output_file_path="graph.png")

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
