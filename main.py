"""
MCP Client - Cliente de Protocolo de Contexto de Modelo (Model Context Protocol)

Este módulo implementa un agente conversacional utilizando LangGraph que se conecta
a servidores MCP (Model Context Protocol) para obtener herramientas y prompts.

El agente puede:
- Detectar la intención del usuario (saludo o solicitud de productos)
- Extraer información de contacto del mensaje del usuario
- Registrar clientes en base de datos Supabase
- Enviar correos electrónicos personalizados con información de productos

Arquitectura:
    ┌─────────────────────────────────────────────────────────────────┐
    │                        MCP Client                               │
    │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
    │  │   LangGraph  │───▶│  MCP Tools   │───▶│  LLM (Multi) │      │
    │  │   (Flujo)    │    │  (Prompts)   │    │  Provider    │      │
    │  └──────────────┘    └──────────────┘    └──────────────┘      │
    └─────────────────────────────────────────────────────────────────┘
                                    │
                     ┌──────────────┼──────────────┐
                     ▼              ▼              ▼
              ┌───────────┐  ┌───────────┐  ┌───────────┐
              │  FastMCP  │  │  Supabase │  │   Email   │
              │  Server   │  │    MCP    │  │   Tool    │
              └───────────┘  └───────────┘  └───────────┘

Proveedores LLM Soportados:
    - Groq: Inferencia ultra-rápida (RECOMENDADO - 14,400 req/día gratis)
    - Google Gemini: Modelos Gemini 2.5/2.0
    - OpenAI: GPT-4o, GPT-3.5
    - Mistral: Modelos Mistral AI
    - Ollama: Modelos locales (sin límites)

Requisitos de Instalación:
    1. Python 3.13+
    2. uv (gestor de paquetes): pip install uv
    3. Dependencias: uv sync
    4. Variables de entorno en archivo .env

Variables de Entorno Requeridas:
    - LLM_PROVIDER: Proveedor de LLM (groq, gemini, openai, mistral, ollama)
    - LLM_MODEL: Modelo específico del proveedor
    - GROQ_API_KEY: API Key de Groq (si usas Groq)
    - GOOGLE_API_KEY: API Key de Google (si usas Gemini)
    - OPENAI_API_KEY: API Key de OpenAI (si usas OpenAI)
    - FASTMCP_TOKEN: Token de autenticación para FastMCP Cloud

Autenticación Cliente-Servidor MCP:
    El protocolo MCP soporta diferentes mecanismos de autenticación:

    1. Transporte STDIO (stdin/stdout):
       - Autenticación mediante variables de entorno
       - Las credenciales se pasan al proceso hijo vía 'env'
       - Seguro porque las credenciales no viajan por red

    2. Transporte HTTP (streamable_http/sse):
       - Autenticación mediante headers HTTP
       - Header 'Authorization' con Bearer Token
       - Formato: {"headers": {"authorization": "Bearer <token>"}}

    Flujo de autenticación HTTP:
        Cliente                          Servidor
           |                                 |
           |  POST /mcp                      |
           |  Authorization: Bearer token   |
           | ------------------------------> |
           |                                 |  Validar token
           |  200 OK / 401 Unauthorized      |
           | <------------------------------ |

Uso:
    $ uv run main.py

Autor: MKevyn
Versión: 2.0.0
Fecha: Enero 2026
Licencia: MIT
"""

# =============================================================================
# IMPORTACIONES
# =============================================================================
import os
import asyncio
from typing import Literal, TypedDict
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.language_models.chat_models import BaseChatModel
from dotenv import load_dotenv
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END

# =============================================================================
# CONFIGURACIÓN DEL ENTORNO
# =============================================================================
# Cargar variables de entorno desde archivo .env para credenciales seguras
load_dotenv()

# =============================================================================
# CONFIGURACIÓN DE PROVEEDOR LLM
# =============================================================================
# Proveedores soportados: gemini, groq, openai, mistral, ollama
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

# Modelos recomendados por proveedor:
# - groq: llama-3.3-70b-versatile, llama-3.1-8b-instant, mixtral-8x7b-32768, gemma2-9b-it
# - gemini: gemini-2.5-flash, gemini-2.0-flash, gemini-2.5-pro
# - openai: gpt-4o-mini, gpt-4o, gpt-3.5-turbo
# - mistral: mistral-small-latest, mistral-large-latest
# - ollama: llama3.2, mistral, phi3 (requiere Ollama instalado localmente)


def get_llm() -> BaseChatModel:
    """
    Factory function que retorna el LLM configurado según las variables de entorno.

    Soporta múltiples proveedores:
    - groq: Inferencia ultra-rápida con modelos open-source (14,400 req/día gratis)
    - gemini: Google Gemini (límites variables según tier)
    - openai: GPT-4, GPT-3.5 (de pago)
    - mistral: Modelos Mistral (tier gratuito limitado)
    - ollama: Modelos locales sin límites

    Returns:
        BaseChatModel: Instancia del LLM configurado

    Raises:
        ValueError: Si el proveedor no está soportado
    """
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
        raise ValueError(
            f"Proveedor '{provider}' no soportado. "
            f"Usa: gemini, groq, openai, mistral, ollama"
        )

# =============================================================================
# DEFINICIÓN DEL ESTADO DEL AGENTE
# =============================================================================
# El estado es un diccionario tipado que fluye entre los nodos del grafo.
# Cada nodo puede leer y modificar el estado para pasar información.

class AgentState(TypedDict, total=False):
    """
    Estado compartido del agente entre todos los nodos del grafo.

    Atributos:
        user_message (str): Mensaje original enviado por el usuario.
        client_name (str | None): Nombre del cliente extraído del mensaje.
        client_email (str | None): Correo electrónico extraído del mensaje.
        agent_response (str): Respuesta generada por el agente para el usuario.
        action (str | None): Acción/intención detectada del mensaje del usuario.
    """
    user_message: str
    client_name: str | None
    client_email: str | None
    agent_response: str
    action: str | None

# =============================================================================
# MODELOS DE SALIDA ESTRUCTURADA PARA EL LLM
# =============================================================================
# Estos modelos Pydantic definen la estructura esperada de las respuestas del LLM.
# Permiten validación automática y tipado fuerte de los datos.

class DetectActionOutput(BaseModel):
    """
    Modelo para la respuesta del LLM al detectar la intención del usuario.

    Atributos:
        action (str): Acción detectada ('saludo' o 'informacion_productos').
    """
    action: str


class ClientDataOutput(BaseModel):
    """
    Modelo para la respuesta del LLM al extraer datos del cliente.

    Atributos:
        name (str | None): Nombre del cliente o None si no se encontró.
        email (str | None): Correo electrónico o None si no se encontró.
    """
    name: str | None = None
    email: str | None = None


class GenerateEmailOutput(BaseModel):
    """
    Modelo para la respuesta del LLM al generar el contenido del email.

    Atributos:
        subject (str): Asunto del correo electrónico.
        body (str): Contenido HTML del correo electrónico.
    """
    subject: str
    body: str




# =============================================================================
# FUNCIÓN PRINCIPAL DEL AGENTE
# =============================================================================

async def main():
    """
    Función principal asíncrona que configura y ejecuta el agente MCP.

    Esta función realiza las siguientes operaciones:
    1. Configura la conexión con los servidores MCP (Supabase y servidor personalizado)
    2. Obtiene las herramientas disponibles de los servidores
    3. Define el grafo de LangGraph con los nodos y transiciones
    4. Compila y ejecuta el agente con casos de prueba

    El flujo del agente es:
        START → detect_action → [saludo | informacion_productos]
        - saludo → handle_greeting → END
        - informacion_productos → get_client_info → [show_products | request_info] → END
    """
    # =========================================================================
    # CONFIGURACIÓN DE SERVIDORES MCP
    # =========================================================================
    # MultiServerMCPClient permite conectar a múltiples servidores MCP simultáneamente.
    # Cada servidor puede exponer diferentes herramientas (tools) y prompts.

    mcp_client = MultiServerMCPClient(
        {
            # -----------------------------------------------------------------
            # Servidor de Supabase (Base de Datos)
            # -----------------------------------------------------------------
            # Proporciona herramientas para ejecutar SQL, listar tablas, etc.
            # Se conecta vía stdin/stdout usando el comando instalado globalmente.
            #
            # IMPORTANTE: Se usa 'mcp-server-supabase' (instalación global) en lugar
            # de 'npx -y @supabase/mcp-server-supabase' debido a problemas de
            # compatibilidad con Node.js v25+ donde npx no resuelve correctamente
            # las peer dependencies (@modelcontextprotocol/sdk, zod).
            #
            # Para instalar globalmente:
            #   npm install -g @supabase/mcp-server-supabase @modelcontextprotocol/sdk zod
            #
            # Herramientas disponibles del servidor:
            #   - execute_sql: Ejecutar consultas SQL
            #   - list_tables: Listar tablas de la BD
            #   - list_extensions: Ver extensiones instaladas
            #   - apply_migration: Aplicar migraciones
            #   - get_logs: Obtener logs del proyecto
            #   - Y más... (ver documentación de @supabase/mcp-server-supabase)
            "db-server": {
                "transport": "stdio",
                "command": "mcp-server-supabase",
                "args": [
                    f"--project-ref={os.getenv('SUPABASE_PROJECT_ID')}",
                ],
                # AUTENTICACIÓN STDIO:
                # Las credenciales se pasan como variables de entorno al proceso.
                # El servidor MCP de Supabase requiere SUPABASE_ACCESS_TOKEN para
                # autenticar las llamadas a la API de Supabase Management.
                # Este método es seguro porque las credenciales permanecen en memoria
                # del proceso y no se transmiten por red.
                "env": {
                    "SUPABASE_ACCESS_TOKEN": os.getenv("SUPABASE_ACCESS_TOKEN")
                }
            },
            # -----------------------------------------------------------------
            # Servidor Personalizado (Email y Prompts)
            # -----------------------------------------------------------------
            # Servidor local que expone herramientas de envío de email y
            # prompts personalizados. Debe estar corriendo en localhost:8000.
            #
            # ENDPOINT DE DESPLIEGUE:
            # La URL '/api/mcp' sigue el patrón estándar de APIs REST donde:
            #   - '/api' es el prefijo común para rutas de API
            #   - '/mcp' identifica el endpoint del protocolo MCP
            # Este formato facilita:
            #   - Configuración de proxy reverso (nginx, traefik)
            #   - Separación de rutas estáticas vs API
            #   - Versionado futuro (ej: /api/v2/mcp)
            #
            # AUTENTICACIÓN HTTP:
            # Se utiliza Bearer Token en el header Authorization para autenticar
            # las conexiones al servidor MCP. El servidor debe implementar
            # middleware de validación que:
            #   1. Extraiga el token del header 'Authorization'
            #   2. Valide el token contra una lista de tokens válidos o un servicio
            #   3. Rechace conexiones con 401 Unauthorized si el token es inválido
            #
            # Ejemplo de validación en el servidor (Python/FastAPI):
            #   @app.middleware("http")
            #   async def validate_token(request, call_next):
            #       token = request.headers.get("authorization")
            #       if token != "Bearer my-secret-token":
            #           return JSONResponse(status_code=401, content={"error": "Unauthorized"})
            #       return await call_next(request)
            #
            # SEGURIDAD:
            #   - En desarrollo: HTTP localhost es aceptable
            #   - En producción: SIEMPRE usar HTTPS para proteger el token en tránsito
            #   - Considerar rotación periódica de tokens
            #   - Usar tokens con permisos mínimos necesarios (principio de menor privilegio)
            "my-server": {
                "transport": "streamable_http",
                # URL del endpoint MCP con prefijo /api para despliegue
                # "url": "http://localhost:8000/api/mcp",
                "url": "https://mcp-server-testeando.fastmcp.app/mcp",
                # Header de autenticación Bearer Token
                # El servidor valida este token antes de procesar cualquier request
                "headers": {
                    "authorization": f"Bearer {os.getenv('FASTMCP_TOKEN')}"
                }
            }
        }
    )

    # =========================================================================
    # OBTENCIÓN DE HERRAMIENTAS (TOOLS) DE LOS SERVIDORES MCP
    # =========================================================================
    # Las herramientas son funciones remotas que el agente puede invocar.
    # Se obtienen de todos los servidores configurados de forma asíncrona.

    tools = await mcp_client.get_tools()

    # Variables para almacenar referencias a herramientas específicas
    execute_sql_tool = None  # Herramienta para ejecutar consultas SQL en Supabase
    send_email_tool = None   # Herramienta para enviar correos electrónicos

    # Filtrar y asignar las herramientas que necesitamos por nombre
    for tool in tools:
        if tool.name == "execute_sql":
            execute_sql_tool = tool
        elif tool.name == "send_email":
            send_email_tool = tool

    # Validar que las herramientas críticas están disponibles
    if execute_sql_tool is None:
        print("⚠️ Advertencia: Herramienta 'execute_sql' no encontrada - Funcionalidad de BD limitada")
    if send_email_tool is None:
        print("⚠️ Advertencia: Herramienta 'send_email' no encontrada - Envío de emails deshabilitado")

    print(f"✅ Herramientas cargadas exitosamente: {[t.name for t in tools]}")
    print(f"🤖 LLM configurado: {LLM_PROVIDER.upper()} - {LLM_MODEL}")

    # =========================================================================
    # DEFINICIÓN DEL GRAFO DE LANGGRAPH
    # =========================================================================
    # LangGraph permite definir flujos de trabajo como grafos dirigidos.
    # Cada nodo es una función que procesa el estado, y los edges definen
    # las transiciones entre nodos.

    graph = StateGraph(AgentState)

    # -------------------------------------------------------------------------
    # NODOS DEL GRAFO - Funciones de Procesamiento
    # -------------------------------------------------------------------------

    async def detect_action_node(state: AgentState) -> dict:
        """
        Nodo que detecta la intención/acción del mensaje del usuario.

        Utiliza el LLM con salida estructurada para clasificar el mensaje
        en una de las acciones predefinidas: 'saludo' o 'informacion_productos'.

        Args:
            state (AgentState): Estado actual del agente con el mensaje del usuario.

        Returns:
            dict: Diccionario con la acción detectada {"action": "<accion>"}.
        """
        # Solo detectar si no hay acción previa (evita reprocesamiento)
        if not state.get("action"):
            # Obtener el prompt de detección desde el servidor MCP
            prompt = await mcp_client.get_prompt(
                server_name="my-server",
                prompt_name="detect_action",
                arguments={"message": state["user_message"]}
            )
            # Configurar LLM con salida estructurada
            llm = get_llm()
            llm_parsed = llm.with_structured_output(DetectActionOutput)
            llm_response = llm_parsed.invoke(prompt)
            print(f"🔍 Acción detectada: {llm_response.action}")
            return {"action": llm_response.action}
        return {}

    def route_action(state: AgentState) -> Literal["handle_greeting_node", "get_client_info_node"]:
        """
        Router condicional que dirige el flujo según la acción detectada.

        Transiciones:
            - 'saludo' → handle_greeting_node
            - 'informacion_productos' → get_client_info_node

        Args:
            state (AgentState): Estado actual con la acción detectada.

        Returns:
            str: Nombre del siguiente nodo a ejecutar.

        Raises:
            ValueError: Si la acción no es reconocida.
        """
        if state.get("action") == "saludo":
            return "handle_greeting_node"
        elif state.get("action") == "informacion_productos":
            return "get_client_info_node"
        else:
            raise ValueError(f"Acción no reconocida: {state.get('action')}")

    async def handle_greeting_node(state: AgentState) -> dict:
        """
        Nodo que maneja saludos y respuestas generales.

        Genera una respuesta amigable cuando el usuario saluda
        o inicia una conversación general.

        Returns:
            dict: Respuesta de saludo para el usuario.
        """
        return {"agent_response": "¡Hola! ¿En qué puedo ayudarte hoy?"}

    async def get_client_info_node(state: AgentState) -> dict:
        """
        Nodo que extrae información de contacto del mensaje del usuario.

        Utiliza el LLM para identificar nombre y correo electrónico
        en el mensaje proporcionado por el usuario.

        Args:
            state (AgentState): Estado con el mensaje del usuario.

        Returns:
            dict: Datos extraídos {"client_name": str, "client_email": str}.
        """
        # Obtener prompt de extracción de datos del servidor MCP
        prompt = await mcp_client.get_prompt(
            server_name="my-server",
            prompt_name="client_info",
            arguments={"message": state["user_message"]}
        )
        # Procesar con LLM y salida estructurada
        llm = get_llm()
        llm_parsed = llm.with_structured_output(ClientDataOutput)
        llm_response = llm_parsed.invoke(prompt)
        print(f"👤 Datos extraídos: nombre={llm_response.name}, email={llm_response.email}")
        return {
            "client_name": llm_response.name,
            "client_email": llm_response.email
        }

    def route_validate_client_info(state: AgentState) -> Literal["show_products_node", "request_info_node"]:
        """
        Router que valida si se obtuvieron los datos de contacto del cliente.

        Transiciones:
            - Si hay nombre Y email → show_products_node (procesar solicitud)
            - Si falta algún dato → request_info_node (solicitar información)

        Args:
            state (AgentState): Estado con los datos extraídos del cliente.

        Returns:
            str: Nombre del siguiente nodo a ejecutar.
        """
        if state.get("client_name") and state.get("client_email"):
            return "show_products_node"
        else:
            return "request_info_node"

    async def request_info_node(state: AgentState) -> dict:
        """
        Nodo que solicita información faltante al cliente.

        Se activa cuando no se pudo extraer nombre o email del mensaje.
        Solicita al usuario que proporcione sus datos de contacto.

        Returns:
            dict: Mensaje solicitando la información faltante.
        """
        return {
            "agent_response": "Para enviarte información de nuestros productos, necesito tu nombre y correo electrónico. ¿Me los podrías proporcionar?"
        }

    async def show_products_node(state: AgentState) -> dict:
        """
        Nodo principal que registra al cliente y envía información de productos.

        Este nodo ejecuta el flujo completo de conversión:
        1. Registra al cliente en la base de datos Supabase
        2. Consulta los productos disponibles
        3. Genera un email personalizado con LLM
        4. Envía el correo al cliente

        Args:
            state (AgentState): Estado con los datos del cliente validados.

        Returns:
            dict: Mensaje de confirmación para el usuario.
        """
        client_name = state["client_name"]
        client_email = state["client_email"]

        # PASO 1: Registrar cliente en base de datos
        # Nota: Escape básico de comillas para prevenir SQL injection
        safe_name = client_name.replace("'", "''")
        safe_email = client_email.replace("'", "''")
        await execute_sql_tool.ainvoke({
            "query": f"INSERT INTO clients (name, email) VALUES ('{safe_name}', '{safe_email}');"
        })
        print(f"💾 Cliente registrado: {client_name} <{client_email}>")

        # PASO 2: Obtener catálogo de productos
        products_list = await execute_sql_tool.ainvoke({
            "query": "SELECT * FROM products LIMIT 5;"
        })

        # PASO 3: Generar contenido del email con LLM
        email_prompt = await mcp_client.get_prompt(
            server_name="my-server",
            prompt_name="welcome_email",
            arguments={
                "name": client_name,
                "products": str(products_list)
            }
        )
        llm = get_llm()
        llm_parsed = llm.with_structured_output(GenerateEmailOutput)
        llm_response = llm_parsed.invoke(email_prompt)

        # PASO 4: Enviar correo electrónico de bienvenida
        await send_email_tool.ainvoke({
            "to": client_email,
            "subject": llm_response.subject,
            "body": llm_response.body
        })
        print(f"📧 Email de bienvenida enviado a: {client_email}")

        return {
            "agent_response": f"Hola {client_name}, te he enviado un correo a {client_email} con la información de nuestros productos."
        }

    # =========================================================================
    # REGISTRO DE NODOS EN EL GRAFO
    # =========================================================================
    # Cada nodo se registra con un nombre único que se usará en los edges.

    graph.add_node("detect_action_node", detect_action_node)
    graph.add_node("handle_greeting_node", handle_greeting_node)
    graph.add_node("get_client_info_node", get_client_info_node)
    graph.add_node("request_info_node", request_info_node)
    graph.add_node("show_products_node", show_products_node)

    # =========================================================================
    # DEFINICIÓN DE EDGES (CONEXIONES ENTRE NODOS)
    # =========================================================================
    # Los edges definen las transiciones posibles entre nodos.
    # - add_edge: Transición incondicional (siempre sigue al siguiente nodo)
    # - add_conditional_edges: Transición basada en una función de decisión

    # Punto de entrada: START → detect_action_node
    graph.add_edge(START, "detect_action_node")

    # Router de acción: Decide entre saludo o información de productos
    graph.add_conditional_edges(
        "detect_action_node",
        route_action,
        {
            "handle_greeting_node": "handle_greeting_node",
            "get_client_info_node": "get_client_info_node"
        }
    )

    # Transición: Saludo → Fin de conversación
    graph.add_edge("handle_greeting_node", END)

    # Router de validación: Verifica si tenemos datos del cliente
    graph.add_conditional_edges(
        "get_client_info_node",
        route_validate_client_info,
        {
            "show_products_node": "show_products_node",
            "request_info_node": "request_info_node"
        }
    )

    # Transición: Solicitar info → Fin (usuario debe responder)
    graph.add_edge("request_info_node", END)

    # Transición: Mostrar productos → Fin de conversación
    graph.add_edge("show_products_node", END)

    # =========================================================================
    # COMPILACIÓN DEL GRAFO
    # =========================================================================
    # La compilación valida el grafo y lo prepara para su ejecución.
    # Una vez compilado, se puede invocar con diferentes estados iniciales.

    graph_compiled = graph.compile()

    # Generar visualización del grafo (opcional, requiere graphviz)
    try:
        graph_compiled.get_graph().draw_mermaid_png(output_file_path="graph.png")
        print("📊 Diagrama del grafo guardado en: graph.png")
    except Exception as e:
        print(f"⚠️ No se pudo generar la visualización del grafo: {e}")

    # =========================================================================
    # EJECUCIÓN DE PRUEBAS DEL AGENTE
    # =========================================================================
    # Las siguientes pruebas demuestran el flujo completo del agente.
    # Simulan una conversación típica donde:
    #   1. El usuario solicita información pero no proporciona datos
    #   2. El usuario proporciona sus datos de contacto para recibir info
    #
    # Flujo esperado de las pruebas:
    # ┌─────────────────────────────────────────────────────────────────────┐
    # │ PRUEBA 1: Solicitud sin datos de contacto                          │
    # │   Input:  "Hola, me gustaría obtener información..."               │
    # │   Flujo:  START → detect_action → get_client_info → request_info   │
    # │   Output: Solicitud de nombre y correo electrónico                 │
    # ├─────────────────────────────────────────────────────────────────────┤
    # │ PRUEBA 2: Usuario proporciona datos de contacto                    │
    # │   Input:  "MKevyn kevyn_94@outlook.com" (con action preestablecida)│
    # │   Flujo:  START → detect_action → get_client_info → show_products  │
    # │   Output: Confirmación de registro y envío de email                │
    # │   Acciones: INSERT en BD + Envío de correo de bienvenida           │
    # └─────────────────────────────────────────────────────────────────────┘

    print("\n" + "="*60)
    print("🧪 PRUEBA 1: Usuario solicita información de productos")
    print("="*60)
    # Caso: Usuario quiere info pero NO proporciona nombre/email
    # Resultado esperado: El agente debe solicitar los datos de contacto

    state1 = {"user_message": "Hola, me gustaría obtener información sobre sus productos."}
    result1 = await graph_compiled.ainvoke(state1)
    print(f"🤖 Respuesta del agente: {result1.get('agent_response', 'Sin respuesta')}")

    print("\n" + "="*60)
    print("🧪 PRUEBA 2: Usuario proporciona sus datos de contacto")
    print("="*60)
    # Caso: Usuario proporciona nombre y email (simula continuación de conversación)
    # La action='informacion_productos' se preestablece para simular que ya pasó
    # por el nodo de detección en una conversación previa.
    # Resultado esperado:
    #   1. Extracción de datos: nombre=MKevyn, email=kevyn_94@outlook.com
    #   2. Registro en BD: INSERT INTO clients
    #   3. Envío de email de bienvenida con catálogo de productos

    state2 = {"user_message": "MKevyn kevyn_94@outlook.com", "action": "informacion_productos"}
    result2 = await graph_compiled.ainvoke(state2)
    print(f"🤖 Respuesta del agente: {result2.get('agent_response', 'Sin respuesta')}")

# =============================================================================
# PUNTO DE ENTRADA DEL PROGRAMA
# =============================================================================

asyncio.run(main())
