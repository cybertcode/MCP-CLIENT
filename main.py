"""
MCP Client - Cliente para conectar con servidores MCP (Model Context Protocol)
Este módulo permite la conexión con múltiples servidores MCP para obtener herramientas
que pueden ser utilizadas por agentes de LangGraph.
"""

import os
import asyncio
from typing import Literal
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_google_genai import ChatGoogleGenerativeAI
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
# NODOS DEL GRAFO
# -----------------------------------------------------------------------------

async def detect_action_node(state: AgentState) -> AgentState:
    """
    Nodo que detecta la intención/acción del mensaje del usuario.
    Utiliza un LLM con salida estructurada para clasificar el mensaje.

    Acciones posibles:
    - "saludo": El usuario está saludando
    - "informacion_productos": El usuario quiere información de productos
    """
    if not state.action:
        # Obtener el prompt de detección de acción desde el servidor MCP
        prompt = await client.get_prompt(
            server_name="my-server",
            prompt_name="detect_action",
            arguments={"message": state.user_message}
        )
        # Configurar el LLM con salida estructurada (Google Gemini)
        llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
        llm_parsed = llm.with_structured_output(DetectActionOutput)
        # Invocar el LLM y obtener la acción detectada
        llm_response = llm_parsed.invoke(prompt)
        state.action = llm_response.action
        print(f"Detected action: {state.action}")
    return state

async def route_action(state: AgentState) -> Literal["handle_greeting_node", "get_client_info_node"]:
    """
    Router que decide el siguiente nodo basado en la acción detectada.

    Rutas:
    - "saludo" -> handle_greeting_node
    - "informacion_productos" -> get_client_info_node
    """
    if state.action == "saludo":
        return "handle_greeting_node"
    elif state.action == "informacion_productos":
        return "get_client_info_node"
    else:
        raise ValueError(f"Unknown action: {state.action}")

async def handle_greeting_node(state: AgentState) -> AgentState:
    """
    Nodo que maneja saludos y respuestas generales.
    Responde con un saludo amigable al usuario.
    """
    state.agent_response = "¡Hola! ¿En qué puedo ayudarte hoy?"
    return state

async def get_client_info_node(state: AgentState) -> AgentState:
    """
    Nodo que extrae información del cliente desde el mensaje del usuario.
    Utiliza un LLM para parsear nombre y email del mensaje.
    """
    # Obtener el prompt para extraer datos del cliente
    prompt = await client.get_prompt(
        server_name="db-server",
        prompt_name="get_client_info",
        arguments={"message": state.user_message}
    )
    # Configurar el LLM con salida estructurada para datos del cliente (Google Gemini)
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
    llm_parsed = llm.with_structured_output(ClientDataOutput)
    # Invocar el LLM y extraer nombre y email
    llm_response = llm_parsed.invoke(prompt)
    state.client_name = llm_response.client_name
    state.client_email = llm_response.client_email
    return state

async def route_validate_client_info(state: AgentState) -> Literal["show_products_node", "__end__"]:
    """
    Router que valida si se encontró información del cliente.

    Rutas:
    - Cliente válido (nombre y email) -> show_products_node
    - Cliente inválido -> __end__ (termina el flujo)
    """
    if state.client_name and state.client_email:
        return "show_products_node"
    else:
        state.agent_response = "No pude encontrar tu información en la base de datos. Por favor, regístrate primero."
        return "__end__"

async def show_products_node(state: AgentState) -> AgentState:
    """
    Nodo que registra al cliente y envía email con productos.

    Flujo:
    1. Guardar información del cliente en la base de datos
    2. Obtener lista de productos disponibles
    3. Generar email personalizado con LLM
    4. Enviar email al cliente
    """
    # Paso 1: Insertar cliente en la base de datos
    await execute_sql_tool.ainvoke({
        "query": f"INSERT INTO clients (name, email) VALUES ('{state.client_name}', '{state.client_email}');"
    })
    print(f"Client info saved: {state.client_name}, {state.client_email}")

    # Paso 2: Obtener lista de productos (máximo 5)
    products_list: str = await execute_sql_tool.ainvoke({
        "query": "SELECT * FROM products LIMIT 5;"
    })

    # Paso 3: Generar contenido del email con LLM
    email_prompt = await client.get_prompt(
        server_name="my-server",
        prompt_name="welcome_email",
        arguments={
            "name": state.client_name,
            "products": products_list
        }
    )
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
    llm_parsed = llm.with_structured_output(GenerateEmailOutput)
    llm_response = llm_parsed.invoke(email_prompt)

    # Paso 4: Enviar email de bienvenida con productos
    await send_email_tool.ainvoke({
        "to": state.client_email,
        "subject": llm_response.subject,
        "body": llm_response.body
    })
    print(f"Welcome email sent to: {state.client_email}")

    # Establecer respuesta final para el usuario
    state.agent_response = f"Hola {state.client_name}, te he enviado un correo con la información de nuestros productos."
    return state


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
    initial_state = {
        "user_message": "Hola.",
    }
    currect_state = await graph_compiled.ainvoke(initial_state)
    print(f"Agent response: {currect_state['agent_response']}")

# Punto de entrada del programa
asyncio.run(main())
