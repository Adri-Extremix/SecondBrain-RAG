import { Database } from "bun:sqlite";
import { getLoadablePath } from "sqlite-vec";
import { pipeline, env } from "@xenova/transformers";
import { Command } from "commander";
import { Glob } from "bun";
import os from "node:os";
import path from "node:path";
import fs from "node:fs";

env.allowLocalModels = false;
env.useBrowserCache = false;

if (os.platform() === "darwin") {
  Database.setCustomSQLite("/opt/homebrew/opt/sqlite/lib/libsqlite3.dylib");
}

function initDb(basePath: string) {
  const dbPath = path.join(basePath, ".rag.sqlite");
  const db = new Database(dbPath);
  db.loadExtension(getLoadablePath());

  db.exec(`
    CREATE TABLE IF NOT EXISTS docs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      path TEXT,
      chunk_index INTEGER,
      content TEXT,
      mtime INTEGER,
      start_line INTEGER,
      end_line INTEGER
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS vec_docs USING vec0(
      rowid INTEGER PRIMARY KEY,
      embedding float[384]
    );
  `);

  try {
    db.run("ALTER TABLE docs ADD COLUMN start_line INTEGER");
  } catch (e) {}
  try {
    db.run("ALTER TABLE docs ADD COLUMN end_line INTEGER");
  } catch (e) {}

  return db;
}

interface Chunk {
  content: string;
  startLine: number;
  endLine: number;
}

let extractor: any = null;
async function getEmbedding(text: string): Promise<Float32Array> {
  if (!extractor) {
    extractor = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  }
  const output = await extractor(text, { pooling: "mean", normalize: true });
  return output.data as Float32Array;
}

function chunkText(text: string, maxChars: number = 1000): Chunk[] {
  const lines = text.split("\n");
  
  interface Paragraph {
    lines: string[];
    startLine: number;
    endLine: number;
  }

  const paragraphs: Paragraph[] = [];
  let currentLines: string[] = [];
  let currentStartLine = 1;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.trim() === "") {
      if (currentLines.length > 0) {
        paragraphs.push({
          lines: currentLines,
          startLine: currentStartLine,
          endLine: i
        });
        currentLines = [];
      }
    } else {
      if (currentLines.length === 0) {
        currentStartLine = i + 1;
      }
      currentLines.push(line);
    }
  }
  if (currentLines.length > 0) {
    paragraphs.push({
      lines: currentLines,
      startLine: currentStartLine,
      endLine: lines.length
    });
  }

  const subChunks: Chunk[] = [];
  for (const p of paragraphs) {
    const pText = p.lines.join("\n");
    if (pText.length <= maxChars) {
      subChunks.push({
        content: pText,
        startLine: p.startLine,
        endLine: p.endLine
      });
    } else {
      let currentChunkLines: string[] = [];
      let currentChunkStart = p.startLine;
      let currentLength = 0;
      
      for (let j = 0; j < p.lines.length; j++) {
        const line = p.lines[j];
        if (currentLength + line.length > maxChars && currentChunkLines.length > 0) {
          subChunks.push({
            content: currentChunkLines.join("\n"),
            startLine: currentChunkStart,
            endLine: p.startLine + j - 1
          });
          currentChunkLines = [];
          currentChunkStart = p.startLine + j;
          currentLength = 0;
        }
        currentChunkLines.push(line);
        currentLength += line.length + 1;
      }
      if (currentChunkLines.length > 0) {
        subChunks.push({
          content: currentChunkLines.join("\n"),
          startLine: currentChunkStart,
          endLine: p.endLine
        });
      }
    }
  }

  const finalChunks: Chunk[] = [];
  let tempLines: string[] = [];
  let tempStart = 0;
  let tempEnd = 0;
  let tempLength = 0;

  for (const sc of subChunks) {
    if (tempLength + sc.content.length > maxChars && tempLines.length > 0) {
      finalChunks.push({
        content: tempLines.join("\n\n"),
        startLine: tempStart,
        endLine: tempEnd
      });
      tempLines = [];
      tempLength = 0;
    }
    if (tempLines.length === 0) {
      tempStart = sc.startLine;
    }
    tempLines.push(sc.content);
    tempEnd = sc.endLine;
    tempLength += sc.content.length + 2;
  }
  if (tempLines.length > 0) {
    finalChunks.push({
      content: tempLines.join("\n\n"),
      startLine: tempStart,
      endLine: tempEnd
    });
  }

  return finalChunks;
}

function cleanMarkdown(text: string): string {
  let cleaned = text;
  
  // 1. Eliminar imágenes pegadas por defecto en Obsidian: ![[Pasted image YYYYMMDDHHMMSS.png]] (con o sin dimensiones)
  cleaned = cleaned.replace(/!\[\[Pasted image \d+(?:\.\w+)?(?:\|.*?)?\]\]/gi, "");
  
  // 2. Eliminar imágenes estándar pegadas con timestamp: ![Pasted image YYYYMMDDHHMMSS.png](...)
  cleaned = cleaned.replace(/!\[Pasted image \d+(?:\.\w+)?\]\(.*?\)/gi, "");
  
  // 3. Eliminar imágenes incrustadas de Obsidian sin texto descriptivo ![[dibujo.png]] 
  // y para las que tienen texto descriptivo ![[dibujo.png|Texto alternativo]], conservar solo el texto alternativo.
  cleaned = cleaned.replace(/!\[\[([^\]|]+\.\w+)(?:\|([^\]]+))?\]\]/g, (_, __, alt) => alt ? alt.trim() : "");

  // 4. Para imágenes estándar ![Texto descriptivo](ruta.png), conservar el texto alternativo y quitar el enlace.
  cleaned = cleaned.replace(/!\[(.*?)\]\(.*?\)/g, "$1");

  return cleaned;
}

async function processFile(filePath: string, basePath: string, db: Database) {
  const stat = fs.statSync(filePath);
  const relPath = path.relative(basePath, filePath);

  // Clean old
  db.run("DELETE FROM vec_docs WHERE rowid IN (SELECT id FROM docs WHERE path = ?)", [relPath]);
  db.run("DELETE FROM docs WHERE path = ?", [relPath]);

  const content = await Bun.file(filePath).text();
  const cleanedContent = cleanMarkdown(content);
  const chunks = chunkText(cleanedContent);

  const insertDoc = db.prepare("INSERT INTO docs (path, chunk_index, content, mtime, start_line, end_line) VALUES (?, ?, ?, ?, ?, ?) RETURNING id");
  const insertVec = db.prepare("INSERT INTO vec_docs (rowid, embedding) VALUES (?, ?)");

  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i];
    const emb = await getEmbedding(chunk.content);

    // Convert Float32Array to Buffer or Uint8Array
    const embBuffer = new Uint8Array(emb.buffer);

    db.transaction(() => {
      const { id } = insertDoc.get(relPath, i, chunk.content, stat.mtimeMs, chunk.startLine, chunk.endLine) as { id: number };
      insertVec.run(id, embBuffer);
    })();
  }
  console.log(`Indexed: ${relPath} (${chunks.length} chunks)`);
}

const program = new Command();
program.name("rag").description("Local RAG Engine");

program.command("index")
  .requiredOption("--path <dir>", "Knowledge base directory")
  .action(async (options) => {
    const basePath = path.resolve(options.path);
    const db = initDb(basePath);
    const glob = new Glob("**/*.md");
    for await (const file of glob.scan({ cwd: basePath, absolute: true })) {
      // Evitar indexar archivos temporales o internos
      if (file.includes("/.git/") || file.includes("/.agents/")) {
        continue;
      }
      await processFile(file, basePath, db);
    }
    console.log("Index complete.");

    // Instalar automáticamente la Skill de Gemini CLI en el directorio destino
    try {
      const currentScriptPath = import.meta.filename;
      const skillDir = path.join(basePath, ".agents", "skills", "rag-knowledge-base");
      fs.mkdirSync(skillDir, { recursive: true });

      const skillContent = `---
name: rag-knowledge-base
description: "Integration with local RAG engine to query and update the knowledge base."
---

# Local RAG Knowledge Base Integration

You have access to a local Retrieval-Augmented Generation (RAG) engine that indexes markdown files for semantic search.

The RAG engine is located at \`${currentScriptPath}\`.

## Commands

Whenever you need to interact with the user's knowledge base, use the \`run_command\` tool to execute these commands:

1.  **Search the knowledge base**:
    Use this to find relevant information before answering user questions or when looking for related notes.
    \`\`\`bash
    bun run "${currentScriptPath}" search --path <KNOWLEDGE_BASE_DIR> "your query"
    \`\`\`

2.  **Index the entire knowledge base**:
    Use this if the user explicitly asks to re-index or if the index is missing.
    \`\`\`bash
    bun run "${currentScriptPath}" index --path <KNOWLEDGE_BASE_DIR>
    \`\`\`

3.  **Update specific files**:
    CRITICAL: **Every time** you create, modify, or delete a markdown file in the knowledge base, you MUST run this command immediately after to keep the index up-to-date.
    \`\`\`bash
    bun run "${currentScriptPath}" update --path <KNOWLEDGE_BASE_DIR> --files path/to/file1.md path/to/file2.md
    \`\`\`

Note: <KNOWLEDGE_BASE_DIR> is typically the root of the workspace.
`;
      fs.writeFileSync(path.join(skillDir, "SKILL.md"), skillContent);
      console.log(`Skill installed automatically at: ${path.join(skillDir, "SKILL.md")}`);
    } catch (e) {
      console.warn("Failed to install Gemini CLI skill automatically:", e);
    }
  });

program.command("update")
  .requiredOption("--path <dir>", "Knowledge base directory")
  .option("--files <files...>", "Files to update")
  .action(async (options) => {
    const basePath = path.resolve(options.path);
    const db = initDb(basePath);
    for (const file of options.files) {
      const fullPath = path.resolve(basePath, file);
      if (fs.existsSync(fullPath)) {
        await processFile(fullPath, basePath, db);
      } else {
        // Handle deletion
        const relPath = path.relative(basePath, fullPath);
        db.run("DELETE FROM vec_docs WHERE rowid IN (SELECT id FROM docs WHERE path = ?)", [relPath]);
        db.run("DELETE FROM docs WHERE path = ?", [relPath]);
        console.log(`Removed: ${relPath}`);
      }
    }
    console.log("Update complete.");
  });

program.command("search")
  .requiredOption("--path <dir>", "Knowledge base directory")
  .argument("<query>", "Search query")
  .action(async (query, options) => {
    const basePath = path.resolve(options.path);
    const db = initDb(basePath);
    const qEmb = await getEmbedding(query);
    const qBuf = new Uint8Array(qEmb.buffer);

    const likeParam = `%${query}%`;
    const stmt = db.prepare(`
      SELECT docs.path, docs.content, docs.start_line, docs.end_line, vec_distance_cosine(vec_docs.embedding, ?) AS distance
      FROM vec_docs
      JOIN docs ON docs.id = vec_docs.rowid
      WHERE vec_docs.rowid IN (
        SELECT rowid FROM vec_docs ORDER BY vec_distance_cosine(embedding, ?) ASC LIMIT 100
      )
      OR docs.content LIKE ?
      OR docs.path LIKE ?
    `);

    const results = stmt.all(qBuf, qBuf, likeParam, likeParam) as { path: string, content: string, start_line: number, end_line: number, distance: number }[];

    function normalizeText(text: string): string {
      return text
        .toLowerCase()
        .normalize("NFD")
        .replace(/[\u0300-\u036f]/g, "");
    }

    const STOPWORDS = new Set([
      // Español
      "como", "funciona", "funcionan", "que", "para", "con", "por", 
      "una", "uno", "unos", "unas", "este", "esta", "estos", "estas", 
      "todo", "todos", "tiene", "tienen", "donde", "sobre", "entre", "cual", "cuales",
      // Inglés
      "how", "does", "work", "works", "working", "what", "why", "who", "where", "when",
      "with", "from", "about", "this", "that", "these", "those", "their", "them", "they",
      "have", "has", "had", "having", "been", "were"
    ]);

    const cleanQuery = normalizeText(query);
    const terms = cleanQuery
      .split(/[\s,.\-\/]+/)
      .filter((t) => t.length > 2 && !STOPWORDS.has(t))
      .map((t) => (t.length > 5 ? t.slice(0, 6) : t));

    const scoredResults = results.map((r) => {
      const normContent = normalizeText(r.content);
      const normPath = normalizeText(r.path);
      
      let termMatches = 0;
      for (const term of terms) {
        if (normContent.includes(term) || normPath.includes(term)) {
          termMatches++;
        }
      }

      const exactPhrase = cleanQuery;
      const hasExactPhrase = normContent.includes(exactPhrase) || normPath.includes(exactPhrase);

      let finalDistance = r.distance;
      if (hasExactPhrase && terms.length > 1) {
        finalDistance -= 0.30; // Gran bonificación por coincidencia de frase exacta multi-palabra
      } else if (terms.length > 0 && termMatches === terms.length) {
        finalDistance -= 0.15; // Bonificación si coinciden todos los términos clave
      } else if (termMatches > 0) {
        finalDistance -= 0.05 * (termMatches / terms.length); // Bonificación proporcional
      }

      return {
        ...r,
        finalDistance: Math.max(0, finalDistance)
      };
    });

    // Ordenamos por la distancia final recalculada
    scoredResults.sort((a, b) => a.finalDistance - b.finalDistance);

    // Mostramos los 5 mejores resultados
    const topResults = scoredResults.slice(0, 5);
    for (const r of topResults) {
      const boostIndicator = r.finalDistance !== r.distance ? ` (boosted: ${r.finalDistance.toFixed(4)})` : "";
      const lineRange = r.start_line && r.end_line ? ` (L${r.start_line}-${r.end_line})` : "";
      console.log(`\n--- ${r.path}${lineRange} (dist: ${r.distance.toFixed(4)}${boostIndicator}) ---`);
      console.log(r.content);
    }
  });

program.parse();
