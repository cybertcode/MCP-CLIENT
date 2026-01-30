# 🤖 MCP Client

Cliente de Protocolo de Contexto de Modelo (Model Context Protocol) que implementa un agente conversacional inteligente usando LangGraph con interfaz web Chainlit.

[![Python](https://img.shields.io/badge/Python-3.13+-blue.svg)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0+-green.svg)](https://langchain.com)
[![Chainlit](https://img.shields.io/badge/Chainlit-2.9+-purple.svg)](https://chainlit.io)

## ✨ Características

- 🔌 **Conexión a servidores MCP** - Conecta con FastMCP Cloud, Supabase y otros
- 🧠 **Multi-proveedor LLM** - Soporta Groq, Gemini, OpenAI, Mistral y Ollama
- 🔄 **Flujo inteligente** - Detecta intenciones y extrae datos automáticamente
- 📧 **Envío de emails** - Genera y envía correos personalizados
- 💾 **Persistencia** - Almacena clientes en Supabase
- 🌐 **Interfaz Web** - Chat interactivo con Chainlit

## 🏗️ Arquitectura

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           MCP Client                                    │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────┐               │
│  │  Chainlit   │───▶│  LangGraph   │───▶│  LLM (Multi) │               │
│  │  (Web UI)   │    │  (Flujo)     │    │  Provider    │               │
│  └─────────────┘    └──────────────┘    └──────────────┘               │
│                            │                                            │
│                     ┌──────┴──────┐                                     │
│                     ▼             ▼                                     │
│              ┌───────────┐  ┌───────────┐                               │
│              │ MCP Tools │  │  Prompts  │                               │
│              └───────────┘  └───────────┘                               │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                     ┌──────────────┼──────────────┐
                     ▼              ▼              ▼
              ┌───────────┐  ┌───────────┐  ┌───────────┐
              │  FastMCP  │  │  Supabase │  │   Email   │
              │  Cloud    │  │    MCP    │  │   Tool    │
              └───────────┘  └───────────┘  └───────────┘
```

## 📦 Requisitos

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (gestor de paquetes)
- Node.js 20+ (para servidor MCP de Supabase local)

## 🚀 Instalación

```bash
# Clonar el repositorio
git clone https://github.com/tu-usuario/mcp-client.git
cd mcp-client

# Instalar dependencias
uv sync

# Copiar archivo de ejemplo de variables de entorno
cp .env.example .env

# Editar .env con tus credenciales
```

## ⚙️ Configuración

### Variables de Entorno

Crea un archivo `.env` en la raíz del proyecto:

```env
# =============================================================================
# CONFIGURACIÓN DEL LLM
# =============================================================================
# Proveedores: groq, gemini, openai, mistral, ollama
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile

# =============================================================================
# API KEYS (según el proveedor que uses)
# =============================================================================
# Groq (RECOMENDADO - 14,400 req/día gratis)
# Obtener en: https://console.groq.com
GROQ_API_KEY=tu_groq_api_key

# Google Gemini
# Obtener en: https://aistudio.google.com/app/apikey
GOOGLE_API_KEY=tu_google_api_key

# OpenAI
OPENAI_API_KEY=tu_openai_api_key

# Mistral
# Obtener en: https://console.mistral.ai
MISTRAL_API_KEY=tu_mistral_api_key

# =============================================================================
# FASTMCP CLOUD
# =============================================================================
# Token de tu servidor MCP en FastMCP Cloud
# Obtener en: https://fastmcp.cloud
FASTMCP_TOKEN=tu_fastmcp_token

# =============================================================================
# SUPABASE (opcional, para servidor MCP local)
# =============================================================================
SUPABASE_PROJECT_ID=tu_proyecto_id
SUPABASE_ACCESS_TOKEN=tu_access_token
```

### Proveedores LLM Soportados

| Proveedor   | Modelos Recomendados                            | Límites Gratis | API Key                                            |
| ----------- | ----------------------------------------------- | -------------- | -------------------------------------------------- |
| **Groq** 🔥 | `llama-3.3-70b-versatile`, `mixtral-8x7b-32768` | 14,400 req/día | [console.groq.com](https://console.groq.com)       |
| **Gemini**  | `gemini-2.5-flash`, `gemini-2.0-flash`          | ~20 req/día    | [aistudio.google.com](https://aistudio.google.com) |
| **OpenAI**  | `gpt-4o-mini`, `gpt-4o`                         | De pago        | [platform.openai.com](https://platform.openai.com) |
| **Mistral** | `mistral-small-latest`                          | Limitado       | [console.mistral.ai](https://console.mistral.ai)   |
| **Ollama**  | `llama3.2`, `mistral`, `phi3`                   | Sin límites    | [ollama.ai](https://ollama.ai) (local)             |

## 🎮 Uso

### 🌐 Interfaz Web (Chainlit) - RECOMENDADO

```bash
# Iniciar la interfaz web
uv run chainlit run app.py --port 8080
```

Abre tu navegador en: **http://localhost:8080**

![Chainlit Interface](https://chainlit.io/images/chainlit-banner.png)

### 💻 Línea de Comandos (CLI)

```bash
# Ejecutar el cliente por terminal
uv run main.py
```

### Ejemplo de Ejecución

```
✅ Herramientas cargadas exitosamente: ['execute_sql', 'send_email', ...]
🤖 LLM configurado: GROQ - llama-3.3-70b-versatile
📊 Diagrama del grafo guardado en: graph.png

============================================================
🧪 PRUEBA 1: Usuario solicita información de productos
============================================================
🔍 Acción detectada: informacion_productos
👤 Datos extraídos: nombre=None, email=None
🤖 Respuesta: Para enviarte información, necesito tu nombre y email.

============================================================
🧪 PRUEBA 2: Usuario proporciona sus datos
============================================================
👤 Datos extraídos: nombre=MKevyn, email=kevyn_94@outlook.com
💾 Cliente registrado: MKevyn <kevyn_94@outlook.com>
📧 Email de bienvenida enviado a: kevyn_94@outlook.com
🤖 Respuesta: Hola MKevyn, te he enviado un correo con la información.
```

## 🔧 Cambiar de Modelo LLM

Simplemente edita las variables en tu `.env`:

```env
# Usar Groq con Llama 3.3
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile

# O usar Gemini
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash

# O usar OpenAI
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini

# O usar modelos locales con Ollama
LLM_PROVIDER=ollama
LLM_MODEL=llama3.2
```

## 📁 Estructura del Proyecto

```
mcp-client/
├── main.py           # Agente MCP por línea de comandos (CLI)
├── app.py            # Interfaz web con Chainlit
├── pyproject.toml    # Dependencias del proyecto
├── .env              # Variables de entorno (no commitear)
├── .env.example      # Ejemplo de variables de entorno
├── .chainlit/        # Configuración de Chainlit
├── chainlit.md       # Mensaje de bienvenida de Chainlit
├── graph.png         # Diagrama del flujo generado
├── langgraph.json    # Configuración de LangGraph Studio
├── README.md         # Este archivo
└── uv.lock           # Lock de dependencias
```

## 🔄 Flujo del Agente

```mermaid
graph TD
    A[START] --> B[detect_action_node]
    B --> C{route_action}
    C -->|saludo| D[handle_greeting_node]
    C -->|informacion_productos| E[get_client_info_node]
    D --> F[END]
    E --> G{route_validate_client_info}
    G -->|datos completos| H[show_products_node]
    G -->|datos incompletos| I[request_info_node]
    H --> F
    I --> F
```

## 🛡️ Autenticación MCP

### Transporte HTTP (FastMCP Cloud)

```python
MultiServerMCPClient({
    "my-server": {
        "transport": "streamable_http",
        "url": "https://tu-servidor.fastmcp.app/mcp",
        "headers": {
            "authorization": f"Bearer {os.getenv('FASTMCP_TOKEN')}"
        }
    }
})
```

### Transporte STDIO (Local)

```python
MultiServerMCPClient({
    "supabase": {
        "transport": "stdio",
        "command": "mcp-server-supabase",
        "args": ["--project-id", PROJECT_ID],
        "env": {"SUPABASE_ACCESS_TOKEN": TOKEN}
    }
})
```

## 📝 Licencia

MIT License - ver [LICENSE](LICENSE) para más detalles.

## 👤 Autor

**MKevyn**

---

⭐ Si te fue útil, dale una estrella al repo!
