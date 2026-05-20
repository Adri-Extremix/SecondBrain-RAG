# Plan de Implementación: Sistema RAG Local Agnóstico para Bases de Conocimiento

## 🎯 Objetivo
Desarrollar un sistema RAG (Retrieval-Augmented Generation) independiente y reutilizable que pueda aplicarse a **cualquier directorio o base de conocimiento** (Obsidian, Logseq, carpetas de Markdown genéricas, etc.). El sistema permitirá a herramientas como Gemini CLI interactuar de manera natural con los documentos locales, permitiendo buscar información, escribir nuevas notas y sugerir conexiones semánticas, manteniendo el 100% de la privacidad y el rendimiento nativo.

## 🏗️ Arquitectura y Decisiones Técnicas
El sistema se diseñará como una herramienta de línea de comandos (CLI) moderna y ligera:
- **Runtime**: **Bun**. Elegido por su tiempo de arranque casi instantáneo, ejecución nativa de TypeScript y gestión de dependencias integrada y veloz.
- **Agnóstico al Directorio**: La ruta de la base de conocimiento se pasará como argumento o se detectará automáticamente.
- **Base de Datos Vectorial Local**: **SQLite** con la extensión **`sqlite-vec`**. Permite almacenar vectores y metadatos en un único archivo `.sqlite` portable, permitiendo consultas SQL híbridas (texto + vectores).
- **Modelos de Embedding Locales**: **Transformers.js** (HuggingFace). Ejecutará modelos como `all-MiniLM-L6-v2` mediante WebAssembly (WASM) directamente en Bun, garantizando privacidad total y sin necesidad de dependencias de sistema pesadas como Python o PyTorch.
- **Actualización Inteligente**: El motor RAG expondrá comandos para indexación masiva y actualizaciones incrementales (archivo por archivo).

## 🛠️ Fases de Implementación

### Fase 1: Core del Motor RAG (Bun + SQLite)
1. **Configuración del Proyecto**: Inicializar con `bun init`, instalar `transformers.js`, y configurar la extensión `sqlite-vec`.
2. **Motor de Indexación**:
   - `bun run rag.ts index --path /mi/carpeta`: Escanea y genera embeddings para todos los `.md`.
   - `bun run rag.ts update --path /mi/carpeta --files a.md b.md`: Actualización parcial rápida.
3. **Interfaz de Consultas**:
   - `bun run rag.ts search "consulta"`: Devuelve los fragmentos de texto más relevantes y sus rutas.

### Fase 2: Skill de Gemini CLI y Orquestación
1. **Creación de la Skill (`rag-knowledge-base`)**: Definir los comandos para que Gemini CLI sepa cuándo y cómo invocar al motor RAG.
2. **Flujo de Auto-actualización**:
   - Cada vez que Gemini CLI cree o modifique una nota, invocará automáticamente el comando `update` del motor RAG para que el índice esté siempre al día sin intervención del usuario.

### Fase 3: Integración Opcional (Git Hook)
1. **Script de Post-Commit**: Proporcionar un pequeño script para usuarios que modifican notas fuera de Gemini CLI (ej. directamente en Obsidian) y usan Git. El hook detectará cambios y lanzará la actualización incremental del RAG.

## 🧪 Pruebas y Verificación
- **Ligereza**: Verificar que el peso de las dependencias y el tiempo de arranque sean mínimos.
- **Portabilidad**: Comprobar que el archivo `.sqlite` generado es fácilmente movible y consultable.
- **Rendimiento**: Asegurar que la búsqueda semántica tarda una fracción de segundo, siendo el LLM el único cuello de botella real.
