"""
MCP Client - Interfaz Web con Chainlit

Este módulo proporciona una interfaz de chat en el navegador para el agente MCP
utilizando Chainlit. Permite interactuar con el agente de forma visual.

Uso:
    $ chainlit run app.py -w

    -w: Habilita hot-reload para desarrollo

Autor: MKevyn
Versión: 2.0.0
"""

import os
import chainlit as cl
from typing import Literal, TypedDict
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.language_models.chat_models import BaseChatModel
from dotenv import load_dotenv
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END

# =============================================================================
# CONFIGURACIÓN DEL ENTORNO
# =============================================================================
load_dotenv()

# Configuración del LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")


def get_llm() -> BaseChatModel:
    """Factory function que retorna el LLM configurado."""
    provider = LLM_PROVIDER.lower()

    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=LLM_MODEL)
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=LLM_MODEL)
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=LLM_MODEL)
    elif provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model=LLM_MODEL)
    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=LLM_MODEL)
    else:
        raise ValueError(f"Proveedor '{provider}' no soportado.")


# =============================================================================
# MODELOS DE ESTADO Y SALIDA
# =============================================================================

class AgentState(TypedDict, total=False):
    """Estado compartido del agente."""
    user_message: str
    client_name: str | None
    client_email: str | None
    agent_response: str
    action: str | None


class DetectActionOutput(BaseModel):
    """Modelo para detección de intención."""
    action: str


class ClientDataOutput(BaseModel):
    """Modelo para extracción de datos del cliente."""
    name: str | None = None
    email: str | None = None


class GenerateEmailOutput(BaseModel):
    """Modelo para generación de email."""
    subject: str
    body: str


# =============================================================================
# VARIABLES GLOBALES PARA EL AGENTE
# =============================================================================
mcp_client = None
graph_compiled = None
execute_sql_tool = None
send_email_tool = None


# =============================================================================
# INICIALIZACIÓN DEL AGENTE
# =============================================================================

async def initialize_agent():
    """Inicializa el cliente MCP y compila el grafo del agente."""
    global mcp_client, graph_compiled, execute_sql_tool, send_email_tool

    # Configurar cliente MCP
    mcp_client = MultiServerMCPClient(
        {
            "db-server": {
                "transport": "stdio",
                "command": "mcp-server-supabase",
                "args": [f"--project-ref={os.getenv('SUPABASE_PROJECT_ID')}"],
                "env": {"SUPABASE_ACCESS_TOKEN": os.getenv("SUPABASE_ACCESS_TOKEN")}
            },
            "my-server": {
                "transport": "streamable_http",
                "url": "https://mcp-server-testeando.fastmcp.app/mcp",
                "headers": {"authorization": f"Bearer {os.getenv('FASTMCP_TOKEN')}"}
            }
        }
    )

    # Obtener herramientas
    tools = await mcp_client.get_tools()

    for tool in tools:
        if tool.name == "execute_sql":
            execute_sql_tool = tool
        elif tool.name == "send_email":
            send_email_tool = tool

    # Definir nodos del grafo
    async def detect_action_node(state: AgentState) -> dict:
        if not state.get("action"):
            prompt = await mcp_client.get_prompt(
                server_name="my-server",
                prompt_name="detect_action",
                arguments={"message": state["user_message"]}
            )
            llm = get_llm()
            llm_parsed = llm.with_structured_output(DetectActionOutput)
            llm_response = llm_parsed.invoke(prompt)
            return {"action": llm_response.action}
        return {}

    def route_action(state: AgentState) -> Literal["handle_greeting_node", "get_client_info_node"]:
        if state.get("action") == "saludo":
            return "handle_greeting_node"
        elif state.get("action") == "informacion_productos":
            return "get_client_info_node"
        else:
            raise ValueError(f"Acción no reconocida: {state.get('action')}")

    async def handle_greeting_node(state: AgentState) -> dict:
        return {"agent_response": "¡Hola! 👋 ¿En qué puedo ayudarte hoy? Puedo darte información sobre nuestros productos."}

    async def get_client_info_node(state: AgentState) -> dict:
        prompt = await mcp_client.get_prompt(
            server_name="my-server",
            prompt_name="client_info",
            arguments={"message": state["user_message"]}
        )
        llm = get_llm()
        llm_parsed = llm.with_structured_output(ClientDataOutput)
        llm_response = llm_parsed.invoke(prompt)
        return {
            "client_name": llm_response.name,
            "client_email": llm_response.email
        }

    def route_validate_client_info(state: AgentState) -> Literal["show_products_node", "request_info_node"]:
        if state.get("client_name") and state.get("client_email"):
            return "show_products_node"
        else:
            return "request_info_node"

    async def request_info_node(state: AgentState) -> dict:
        return {
            "agent_response": "📝 Para enviarte información de nuestros productos, necesito tu **nombre** y **correo electrónico**.\n\n¿Me los podrías proporcionar?"
        }

    async def show_products_node(state: AgentState) -> dict:
        client_name = state["client_name"]
        client_email = state["client_email"]

        # Registrar cliente
        safe_name = client_name.replace("'", "''")
        safe_email = client_email.replace("'", "''")

        if execute_sql_tool:
            await execute_sql_tool.ainvoke({
                "query": f"INSERT INTO clients (name, email) VALUES ('{safe_name}', '{safe_email}');"
            })

            # Obtener productos
            products_list = await execute_sql_tool.ainvoke({
                "query": "SELECT * FROM products LIMIT 5;"
            })

            # Generar y enviar email
            if send_email_tool:
                email_prompt = await mcp_client.get_prompt(
                    server_name="my-server",
                    prompt_name="welcome_email",
                    arguments={"name": client_name, "products": str(products_list)}
                )
                llm = get_llm()
                llm_parsed = llm.with_structured_output(GenerateEmailOutput)
                llm_response = llm_parsed.invoke(email_prompt)

                await send_email_tool.ainvoke({
                    "to": client_email,
                    "subject": llm_response.subject,
                    "body": llm_response.body
                })

        return {
            "agent_response": f"✅ ¡Perfecto **{client_name}**!\n\n📧 Te he enviado un correo a **{client_email}** con toda la información de nuestros productos.\n\n¡Revisa tu bandeja de entrada!"
        }

    # Construir grafo
    graph = StateGraph(AgentState)

    graph.add_node("detect_action_node", detect_action_node)
    graph.add_node("handle_greeting_node", handle_greeting_node)
    graph.add_node("get_client_info_node", get_client_info_node)
    graph.add_node("request_info_node", request_info_node)
    graph.add_node("show_products_node", show_products_node)

    graph.add_edge(START, "detect_action_node")
    graph.add_conditional_edges("detect_action_node", route_action)
    graph.add_edge("handle_greeting_node", END)
    graph.add_conditional_edges("get_client_info_node", route_validate_client_info)
    graph.add_edge("request_info_node", END)
    graph.add_edge("show_products_node", END)

    graph_compiled = graph.compile()

    return tools


# =============================================================================
# EVENTOS DE CHAINLIT
# =============================================================================

@cl.on_chat_start
async def on_chat_start():
    """Se ejecuta cuando un usuario inicia una nueva conversación."""
    # Mensaje de bienvenida
    await cl.Message(
        content=f"""# 🤖 MCP Client Agent

¡Bienvenido! Soy un agente inteligente conectado a servidores MCP.

**Configuración actual:**
- 🧠 LLM: `{LLM_PROVIDER.upper()}` - `{LLM_MODEL}`

**¿Qué puedo hacer?**
- 👋 Saludarte y responder preguntas generales
- 📦 Darte información sobre productos
- 📧 Enviarte un correo con nuestro catálogo

---
*Escribe un mensaje para comenzar...*
"""
    ).send()

    # Inicializar agente con mensaje de progreso
    msg = cl.Message(content="⏳ Conectando con servidores MCP...")
    await msg.send()

    try:
        tools = await initialize_agent()
        msg.content = f"✅ **Agente listo!**\n\n📦 {len(tools)} herramientas cargadas"
        await msg.update()
    except Exception as e:
        msg.content = f"❌ Error al inicializar: {str(e)}"
        await msg.update()


@cl.on_message
async def on_message(message: cl.Message):
    """Se ejecuta cada vez que el usuario envía un mensaje."""
    global graph_compiled

    if not graph_compiled:
        await cl.Message(content="❌ El agente no está inicializado. Recarga la página.").send()
        return

    # Mostrar indicador de pensamiento
    msg = cl.Message(content="🤔 Procesando...")
    await msg.send()

    try:
        # Ejecutar el grafo
        state = {"user_message": message.content}
        result = await graph_compiled.ainvoke(state)

        # Actualizar con la respuesta
        response = result.get("agent_response", "No pude procesar tu mensaje.")
        msg.content = response
        await msg.update()

    except Exception as e:
        msg.content = f"❌ Error: {str(e)}"
        await msg.update()


# =============================================================================
# CONFIGURACIÓN DE CHAINLIT
# =============================================================================

# Archivo de configuración para Chainlit (opcional)
# Crear .chainlit/config.toml si necesitas personalizar más
