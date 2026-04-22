/**
 * Chunk review extension
 *
 * Hybrid chunking:
 * - Cheap model proposes semantic chunk ranges from only the last assistant message
 * - Deterministic validation enforces coverage, order, fence integrity, and size caps
 * - Falls back to deterministic chunking when planning is invalid or unavailable
 */

import { readFileSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { createHash } from "node:crypto";

import {
  complete,
  type Api,
  type Model,
  type UserMessage,
} from "@mariozechner/pi-ai";
import {
  BorderedLoader,
  getMarkdownTheme,
  type ExtensionAPI,
  type ExtensionContext,
  type ModelRegistry,
} from "@mariozechner/pi-coding-agent";
import {
  type Component,
  Editor,
  type EditorTheme,
  type Focusable,
  Key,
  Markdown,
  matchesKey,
  truncateToWidth,
  type TUI,
  visibleWidth,
  wrapTextWithAnsi,
} from "@mariozechner/pi-tui";

type ChunkKind = "code" | "warning" | "explanation" | "next-steps";
type ChunkPriority = "normal" | "high";

interface ResponseChunk {
  title: string;
  body: string;
  kind: ChunkKind;
  priority: ChunkPriority;
  startLine?: number;
  endLine?: number;
}

interface ChunkPlanChunk {
  title?: string;
  startLine?: number;
  endLine?: number;
  kind?: string;
  priority?: string;
}

interface ChunkPlanResult {
  chunks?: ChunkPlanChunk[];
}

interface ChunkPreparationResult {
  chunks: ResponseChunk[];
  method: "llm" | "fallback";
  modelId: string;
  reason?: string;
  cached?: boolean;
}

interface AssistantMessageInfo {
  text: string;
  messageKey: string;
}

interface ChunkCacheRecord {
  version: 1;
  messageKey: string;
  contentHash: string;
  chunks: ResponseChunk[];
  method: "llm";
  modelId: string;
  createdAt: number;
}

interface ChunkReviewStyles {
  border: (text: string) => string;
  dim: (text: string) => string;
  accent: (text: string) => string;
  success: (text: string) => string;
  warning: (text: string) => string;
  error: (text: string) => string;
  muted: (text: string) => string;
  bold: (text: string) => string;
}

const DEFAULT_MODEL_PROVIDER =
  process.env.PI_CHUNK_MODEL_PROVIDER ?? "openai-codex";
const DEFAULT_MODEL_ID = process.env.PI_CHUNK_MODEL_ID ?? "gpt-5.4-mini";
const HAIKU_MODEL_ID = "claude-haiku-4-5";

const TARGET_CHUNK_CHARS = Number.parseInt(
  process.env.PI_CHUNK_SOFT_CHARS ?? "900",
  10,
);
const MAX_CHUNK_CHARS = Number.parseInt(
  process.env.PI_CHUNK_HARD_CHARS ?? "1400",
  10,
);
const TARGET_CHUNK_LINES = Number.parseInt(
  process.env.PI_CHUNK_SOFT_LINES ?? "28",
  10,
);
const MAX_CHUNK_LINES = Number.parseInt(
  process.env.PI_CHUNK_HARD_LINES ?? "40",
  10,
);
const MAX_TITLE_CHARS = 64;
const CHUNK_CACHE_DIR = resolve(
  process.env.HOME ?? "/home/za",
  ".pi/agent/cache/chunk",
);

const PLANNER_SYSTEM_PROMPT = readFileSync(
  new URL("./CHUNKING-PROMPT.md", import.meta.url),
  "utf8",
).trim();

function cleanTitle(text: string): string {
  return text
    .replace(/^#{1,6}\s+/, "")
    .replace(/^>\s+/, "")
    .replace(/^[-*+]\s+/, "")
    .replace(/^\d+[.)]\s+/, "")
    .replace(/\[(.*?)\]\((.*?)\)/g, "$1")
    .replace(/`+/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function shorten(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return text.slice(0, maxChars - 1).trimEnd() + "…";
}

function normalizeKind(value: string | undefined): ChunkKind | null {
  const normalized = (value ?? "").trim().toLowerCase();
  if (normalized === "code") return "code";
  if (normalized === "warning") return "warning";
  if (normalized === "explanation") return "explanation";
  if (
    normalized === "next-steps" ||
    normalized === "next_steps" ||
    normalized === "next steps"
  ) {
    return "next-steps";
  }
  return null;
}

function normalizePriority(
  value: string | undefined,
  kind: ChunkKind,
): ChunkPriority {
  const normalized = (value ?? "").trim().toLowerCase();
  if (normalized === "high") return "high";
  if (normalized === "normal") return "normal";
  return kind === "warning" ? "high" : "normal";
}

function isFenceLine(line: string): boolean {
  return /^(```|~~~)/.test(line.trim());
}

function countFenceMarkers(text: string): number {
  return text.split("\n").filter((line) => isFenceLine(line)).length;
}

function getLineCount(text: string): number {
  return text.length === 0 ? 0 : text.split("\n").length;
}

function containsCode(text: string): boolean {
  if (/^(```|~~~)/m.test(text)) return true;
  if (/^ {4,}\S/m.test(text)) return true;
  if (/\b(function|class|const|let|var|import|export)\b/.test(text)) {
    return true;
  }
  if (/=>|\{\s*$|^\s*\}/m.test(text)) {
    return true;
  }
  if (/\b(if|for|while|switch|catch)\s*\(/.test(text)) {
    return true;
  }
  if (/\breturn\b[^\n]*[;)]/.test(text)) {
    return true;
  }
  return false;
}

function looksLikeWarning(text: string): boolean {
  return /(warning|caution|careful|danger|risk|gotcha|important|blocker|pitfall|note:|avoid)\b/i.test(
    text,
  );
}

function looksLikeNextSteps(text: string, title?: string): boolean {
  if (
    /(next steps?|follow-?up|todo|action items?|what to do next)/i.test(
      title ?? "",
    )
  ) {
    return true;
  }
  if (/^(next steps?|todo|follow-?up|action items?)\b/i.test(text.trim())) {
    return true;
  }

  const lines = text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

  const listLines = lines.filter((line) => /^[-*+]\s|^\d+[.)]\s/.test(line));
  if (listLines.length >= 2) {
    const imperativeCount = listLines.filter((line) =>
      /\b(add|update|remove|run|check|verify|fix|create|review|test|refactor|document|reload)\b/i.test(
        line,
      ),
    ).length;
    if (imperativeCount >= 1) {
      return true;
    }
  }

  return false;
}

function extractFenceLanguage(text: string): string | null {
  const match = text.match(/^(```|~~~)([^\n]*)/m);
  if (!match) return null;
  const lang = match[2].trim().split(/\s+/)[0];
  return lang || null;
}

function inferChunkKind(text: string, title?: string): ChunkKind {
  if (looksLikeWarning(`${title ?? ""}\n${text}`)) return "warning";
  if (looksLikeNextSteps(text, title)) return "next-steps";
  if (containsCode(text)) return "code";
  return "explanation";
}

function deriveTitle(
  body: string,
  fallbackIndex: number,
  kind: ChunkKind,
): string {
  if (kind === "code") {
    const lang = extractFenceLanguage(body);
    if (lang) {
      return shorten(`${lang}: code review`, MAX_TITLE_CHARS);
    }
    return `Code chunk ${fallbackIndex}`;
  }

  for (const line of body.split("\n")) {
    const cleaned = cleanTitle(line);
    if (cleaned && !isFenceLine(cleaned)) {
      return shorten(cleaned, MAX_TITLE_CHARS);
    }
  }

  if (kind === "warning") return `Warning ${fallbackIndex}`;
  if (kind === "next-steps") return `Next steps ${fallbackIndex}`;
  return `Chunk ${fallbackIndex}`;
}

function splitIntoBlocks(text: string): string[] {
  const blocks: string[] = [];
  const current: string[] = [];
  let inFence = false;

  const flush = () => {
    const block = current.join("\n").trim();
    if (block) blocks.push(block);
    current.length = 0;
  };

  for (const line of text.split("\n")) {
    const trimmed = line.trim();
    if (!inFence && trimmed === "") {
      flush();
      continue;
    }

    current.push(line);

    if (isFenceLine(trimmed)) {
      inFence = !inFence;
    }
  }

  flush();
  return blocks;
}

function splitTextBlock(
  block: string,
  maxChars: number,
  maxLines: number,
): string[] {
  if (block.length <= maxChars && getLineCount(block) <= maxLines) {
    return [block];
  }

  const pieces: string[] = [];
  let current: string[] = [];
  let currentLength = 0;

  const flush = () => {
    const piece = current.join("\n").trim();
    if (piece) pieces.push(piece);
    current = [];
    currentLength = 0;
  };

  for (const line of block.split("\n")) {
    if (line.length > maxChars) {
      flush();
      const lineParts = line.match(
        new RegExp(`.{1,${Math.max(1, maxChars)}}`, "g"),
      ) ?? [line];
      for (const part of lineParts) {
        const trimmed = part.trim();
        if (trimmed) pieces.push(trimmed);
      }
      continue;
    }

    const candidateLength =
      currentLength + (current.length === 0 ? 0 : 1) + line.length;
    const candidateLines = current.length + 1;
    if (
      current.length > 0 &&
      (candidateLength > maxChars || candidateLines > maxLines)
    ) {
      flush();
    }

    current.push(line);
    currentLength += (current.length === 1 ? 0 : 1) + line.length;
  }

  flush();
  return pieces.length > 0 ? pieces : [block];
}

function splitFencedBlock(
  block: string,
  maxChars: number,
  maxLines: number,
): string[] {
  const match = block.match(/^(```|~~~)([^\n]*)\n([\s\S]*?)\n\1\s*$/);
  if (!match) {
    return splitTextBlock(block, maxChars, maxLines);
  }

  const fence = match[1];
  const info = match[2];
  const codeBody = match[3];
  const openFence = `${fence}${info}`;
  const closeFence = fence;
  const wrapperLength = openFence.length + closeFence.length + 2;
  const wrapperLines = 2;
  const bodyMaxChars = Math.max(40, maxChars - wrapperLength);
  const bodyMaxLines = Math.max(4, maxLines - wrapperLines);

  const codePieces = splitTextBlock(codeBody, bodyMaxChars, bodyMaxLines);
  return codePieces.map((piece) => `${openFence}\n${piece}\n${closeFence}`);
}

function splitLongBlock(
  block: string,
  maxChars: number,
  maxLines: number,
): string[] {
  if (isFenceLine(block.trimStart())) {
    return splitFencedBlock(block, maxChars, maxLines);
  }
  return splitTextBlock(block, maxChars, maxLines);
}

function splitIntoSections(
  text: string,
): Array<{ heading?: string; body: string }> {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const sections: Array<{ heading?: string; body: string }> = [];
  let currentHeading: string | undefined;
  let currentLines: string[] = [];
  let inFence = false;
  let sawHeading = false;

  const flush = () => {
    const body = currentLines.join("\n").trim();
    if (body || currentHeading) {
      sections.push({ heading: currentHeading, body });
    }
    currentHeading = undefined;
    currentLines = [];
  };

  for (const line of lines) {
    if (!inFence) {
      const headingMatch = line.match(/^#{1,6}\s+(.+?)\s*#*\s*$/);
      if (headingMatch) {
        sawHeading = true;
        flush();
        currentHeading = cleanTitle(headingMatch[1]) || undefined;
        continue;
      }
    }

    currentLines.push(line);

    if (isFenceLine(line)) {
      inFence = !inFence;
    }
  }

  flush();

  if (!sawHeading) {
    return [{ body: text.trim() }].filter((section) => section.body.length > 0);
  }

  return sections.filter(
    (section) => section.body.length > 0 || !!section.heading,
  );
}

function fallbackChunkAssistantResponse(text: string): ResponseChunk[] {
  const sections = splitIntoSections(text);
  const chunks: ResponseChunk[] = [];

  for (const section of sections) {
    const rawBlocks = splitIntoBlocks(section.body).flatMap((block) =>
      splitLongBlock(block, MAX_CHUNK_CHARS, MAX_CHUNK_LINES),
    );

    let currentBlocks: string[] = [];
    let currentLength = 0;
    let currentLines = 0;
    let partIndex = 1;

    const flush = () => {
      if (currentBlocks.length === 0) return;
      const body = currentBlocks.join("\n\n").trim();
      const kind = inferChunkKind(body, section.heading);
      const baseTitle =
        section.heading || deriveTitle(body, chunks.length + 1, kind);
      const title =
        partIndex === 1 ? baseTitle : `${baseTitle} (part ${partIndex})`;
      chunks.push({
        title: shorten(title, MAX_TITLE_CHARS),
        body,
        kind,
        priority: kind === "warning" ? "high" : "normal",
      });
      currentBlocks = [];
      currentLength = 0;
      currentLines = 0;
      partIndex += 1;
    };

    for (let i = 0; i < rawBlocks.length; i++) {
      const block = rawBlocks[i];
      const blockKind = inferChunkKind(block, section.heading);
      const blockLength = block.length;
      const blockLines = getLineCount(block);
      const separatorLength = currentBlocks.length === 0 ? 0 : 2;
      const separatorLines = currentBlocks.length === 0 ? 0 : 1;

      const shouldIsolate = blockKind === "warning";
      const isCodeBlock = blockKind === "code";

      if (shouldIsolate && currentBlocks.length > 0) {
        flush();
      }

      if (
        isCodeBlock &&
        currentBlocks.length === 1 &&
        inferChunkKind(currentBlocks[0], section.heading) !== "code" &&
        currentLength <= 220 &&
        currentLength + separatorLength + blockLength <= TARGET_CHUNK_CHARS &&
        currentLines + separatorLines + blockLines <= TARGET_CHUNK_LINES
      ) {
        currentBlocks.push(block);
        currentLength += separatorLength + blockLength;
        currentLines += separatorLines + blockLines;
        flush();
        continue;
      }

      if (isCodeBlock && currentBlocks.length > 0) {
        flush();
      }

      if (
        currentBlocks.length > 0 &&
        (currentLength + separatorLength + blockLength > TARGET_CHUNK_CHARS ||
          currentLines + separatorLines + blockLines > TARGET_CHUNK_LINES)
      ) {
        flush();
      }

      currentBlocks.push(block);
      currentLength += (currentBlocks.length === 1 ? 0 : 2) + blockLength;
      currentLines += (currentBlocks.length === 1 ? 0 : 1) + blockLines;

      const nextBlock = rawBlocks[i + 1];
      const nextKind = nextBlock
        ? inferChunkKind(nextBlock, section.heading)
        : null;
      const shouldFlushNow =
        shouldIsolate ||
        blockKind === "next-steps" ||
        (isCodeBlock && nextKind !== "explanation") ||
        currentLength >= TARGET_CHUNK_CHARS ||
        currentLines >= TARGET_CHUNK_LINES;

      if (shouldFlushNow) {
        flush();
      }
    }

    flush();
  }

  return chunks.length > 0
    ? chunks
    : [
        {
          title: "Chunk 1",
          body: text.trim() || "(empty response)",
          kind: inferChunkKind(text),
          priority: inferChunkKind(text) === "warning" ? "high" : "normal",
        },
      ];
}

function parseChunkPlan(text: string): ChunkPlanResult | null {
  try {
    let jsonText = text.trim();

    const fencedMatch = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
    if (fencedMatch) {
      jsonText = fencedMatch[1].trim();
    } else {
      const objectMatch = text.match(/\{[\s\S]*\}/);
      if (objectMatch) {
        jsonText = objectMatch[0];
      }
    }

    const parsed = JSON.parse(jsonText);
    if (parsed && Array.isArray(parsed.chunks)) {
      return parsed as ChunkPlanResult;
    }
    return null;
  } catch {
    return null;
  }
}

function buildPlannerUserPrompt(lines: string[]): string {
  const digits = String(lines.length).length;
  const numberedLines = lines
    .map(
      (line, index) =>
        `${String(index + 1).padStart(digits, "0")} | ${line.length === 0 ? " " : line}`,
    )
    .join("\n");

  return [
    `Last assistant message. ${lines.length} total lines.`,
    `Target chunk size: about ${TARGET_CHUNK_CHARS} chars and ${TARGET_CHUNK_LINES} lines when practical.`,
    `Hard cap: never plan chunks beyond about ${MAX_CHUNK_CHARS} chars or ${MAX_CHUNK_LINES} lines.`,
    "",
    numberedLines,
  ].join("\n");
}

function validateChunkPlan(
  plan: ChunkPlanResult,
  lines: string[],
): ResponseChunk[] | null {
  if (!plan.chunks || plan.chunks.length === 0) {
    return null;
  }

  const chunks: ResponseChunk[] = [];
  let expectedStart = 1;

  for (const rawChunk of plan.chunks) {
    const startLine = Number(rawChunk.startLine);
    const endLine = Number(rawChunk.endLine);

    if (!Number.isInteger(startLine) || !Number.isInteger(endLine)) {
      return null;
    }
    if (
      startLine !== expectedStart ||
      endLine < startLine ||
      endLine > lines.length
    ) {
      return null;
    }

    const rawBody = lines.slice(startLine - 1, endLine).join("\n");
    const body = rawBody.trim();
    if (!body) {
      return null;
    }

    if (countFenceMarkers(rawBody) % 2 !== 0) {
      return null;
    }

    const kind =
      normalizeKind(rawChunk.kind) ?? inferChunkKind(body, rawChunk.title);
    const priority = normalizePriority(rawChunk.priority, kind);
    const title = shorten(
      cleanTitle(rawChunk.title || "") ||
        deriveTitle(body, chunks.length + 1, kind),
      MAX_TITLE_CHARS,
    );

    if (
      body.length > MAX_CHUNK_CHARS ||
      getLineCount(rawBody) > MAX_CHUNK_LINES
    ) {
      return null;
    }

    chunks.push({
      title,
      body,
      kind,
      priority,
      startLine,
      endLine,
    });

    expectedStart = endLine + 1;
  }

  if (expectedStart !== lines.length + 1) {
    return null;
  }

  return chunks;
}

function formatKindLabel(kind: ChunkKind): string {
  if (kind === "code") return "";
  if (kind === "warning") return "";
  if (kind === "explanation") return "";
  if (kind === "next-steps") return "NEXT STEPS";
  return kind.toUpperCase();
}

function buildChunkCommentPrompt(
  chunks: ResponseChunk[],
  comments: string[],
): { prompt: string; count: number } | null {
  const activeChunks = chunks
    .map((chunk, index) => ({
      chunk,
      comment: comments[index]?.trim() || "",
    }))
    .filter((entry) => entry.comment.length > 0);

  if (activeChunks.length === 0) {
    return null;
  }

  const parts: string[] = ["Feedback on your response:", ""];

  for (const { chunk, comment } of activeChunks) {
    parts.push(`## ${chunk.title}`);
    if (chunk.priority === "high") {
      parts.push("Priority: high");
    }
    parts.push(comment);
    parts.push("");
  }

  return {
    prompt: parts.join("\n").trim(),
    count: activeChunks.length,
  };
}

function hashText(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}

function getChunkCacheFile(messageKey: string): string {
  const cacheKey = createHash("sha256").update(messageKey).digest("hex");
  return resolve(CHUNK_CACHE_DIR, `${cacheKey}.json`);
}

async function readChunkCache(
  messageKey: string,
  assistantText: string,
): Promise<ChunkPreparationResult | null> {
  try {
    const path = getChunkCacheFile(messageKey);
    const raw = await readFile(path, "utf8");
    const record = JSON.parse(raw) as Partial<ChunkCacheRecord>;

    if (
      record.version !== 1 ||
      record.messageKey !== messageKey ||
      record.contentHash !== hashText(assistantText) ||
      record.method !== "llm" ||
      !Array.isArray(record.chunks) ||
      typeof record.modelId !== "string"
    ) {
      return null;
    }

    return {
      chunks: record.chunks as ResponseChunk[],
      method: "llm",
      modelId: record.modelId,
      cached: true,
    };
  } catch {
    return null;
  }
}

async function writeChunkCache(
  messageKey: string,
  assistantText: string,
  preparation: ChunkPreparationResult,
): Promise<void> {
  if (preparation.method !== "llm") {
    return;
  }

  const record: ChunkCacheRecord = {
    version: 1,
    messageKey,
    contentHash: hashText(assistantText),
    chunks: preparation.chunks,
    method: "llm",
    modelId: preparation.modelId,
    createdAt: Date.now(),
  };

  await mkdir(CHUNK_CACHE_DIR, { recursive: true });
  await writeFile(
    getChunkCacheFile(messageKey),
    JSON.stringify(record, null, 2) + "\n",
    "utf8",
  );
}

function getLastAssistantMessage(
  ctx: ExtensionContext,
): AssistantMessageInfo | null {
  const branch = ctx.sessionManager.getBranch();

  for (let i = branch.length - 1; i >= 0; i--) {
    const entry = branch[i];
    if (entry.type !== "message") continue;

    const msg = entry.message;
    if (!("role" in msg) || msg.role !== "assistant") continue;

    if (msg.stopReason !== "stop") {
      ctx.ui.notify(
        `Last assistant message incomplete (${msg.stopReason})`,
        "error",
      );
      return null;
    }

    const text = msg.content
      .filter(
        (content): content is { type: "text"; text: string } =>
          content.type === "text",
      )
      .map((content) => content.text)
      .join("\n")
      .trim();

    if (!text) {
      continue;
    }

    const entryId =
      "id" in entry && typeof entry.id === "string" ? entry.id : undefined;

    return {
      text,
      messageKey: entryId ?? hashText(text),
    };
  }

  ctx.ui.notify("No assistant messages found", "error");
  return null;
}

async function selectChunkModel(
  currentModel: Model<Api> | undefined,
  modelRegistry: ModelRegistry,
): Promise<Model<Api> | null> {
  const preferred = modelRegistry.find(
    DEFAULT_MODEL_PROVIDER,
    DEFAULT_MODEL_ID,
  );
  if (preferred) {
    const auth = await modelRegistry.getApiKeyAndHeaders(preferred);
    if (auth.ok) {
      return preferred;
    }
  }

  if (currentModel) {
    const auth = await modelRegistry.getApiKeyAndHeaders(currentModel);
    if (auth.ok) {
      return currentModel;
    }
  }

  const haikuModel = modelRegistry.find("anthropic", HAIKU_MODEL_ID);
  if (haikuModel) {
    const auth = await modelRegistry.getApiKeyAndHeaders(haikuModel);
    if (auth.ok) {
      return haikuModel;
    }
  }

  return null;
}

async function prepareChunks(
  ctx: ExtensionContext,
  message: AssistantMessageInfo,
): Promise<ChunkPreparationResult | null> {
  const assistantText = message.text;
  const lines = assistantText.replace(/\r\n/g, "\n").split("\n");
  const cached = await readChunkCache(message.messageKey, assistantText);
  if (cached) {
    return cached;
  }

  const fallbackChunks = fallbackChunkAssistantResponse(assistantText);
  const model = await selectChunkModel(ctx.model, ctx.modelRegistry);

  if (!model) {
    return {
      chunks: fallbackChunks,
      method: "fallback",
      modelId: "deterministic",
      reason: "No chunk-planning model available",
    };
  }

  return ctx.ui.custom<ChunkPreparationResult | null>(
    (tui, theme, _kb, done) => {
      const loader = new BorderedLoader(
        tui,
        theme,
        `Planning chunks using ${model.id}...`,
      );
      loader.onAbort = () => done(null);

      const doPlan = async () => {
        const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
        if (!auth.ok) {
          return {
            chunks: fallbackChunks,
            method: "fallback" as const,
            modelId: model.id,
            reason: auth.error,
          };
        }

        const userMessage: UserMessage = {
          role: "user",
          content: [{ type: "text", text: buildPlannerUserPrompt(lines) }],
          timestamp: Date.now(),
        };

        const response = await complete(
          model,
          { systemPrompt: PLANNER_SYSTEM_PROMPT, messages: [userMessage] },
          {
            apiKey: auth.apiKey,
            headers: auth.headers,
            signal: loader.signal,
          },
        );

        if (response.stopReason === "aborted") {
          return null;
        }

        const responseText = response.content
          .filter(
            (content): content is { type: "text"; text: string } =>
              content.type === "text",
          )
          .map((content) => content.text)
          .join("\n");

        const parsedPlan = parseChunkPlan(responseText);
        const validatedChunks = parsedPlan
          ? validateChunkPlan(parsedPlan, lines)
          : null;

        if (validatedChunks) {
          const preparation = {
            chunks: validatedChunks,
            method: "llm" as const,
            modelId: model.id,
          };
          try {
            await writeChunkCache(
              message.messageKey,
              assistantText,
              preparation,
            );
          } catch {
            // Cache is best-effort. Keep the valid plan.
          }
          return preparation;
        }

        return {
          chunks: fallbackChunks,
          method: "fallback" as const,
          modelId: model.id,
          reason: "Planner output was invalid; used deterministic fallback",
        };
      };

      doPlan()
        .then(done)
        .catch((error) =>
          done({
            chunks: fallbackChunks,
            method: "fallback",
            modelId: model.id,
            reason:
              error instanceof Error
                ? error.message
                : "Planner failed; used deterministic fallback",
          }),
        );

      return loader;
    },
  );
}

class ChunkReviewComponent implements Component, Focusable {
  private readonly chunks: ResponseChunk[];
  private readonly comments: string[];
  private readonly editor: Editor;
  private readonly preview: Markdown;
  private readonly tui: TUI;
  private readonly onDone: (result: string | null) => void;
  private readonly styles: ChunkReviewStyles;
  private currentIndex = 0;
  private showingConfirmation = false;
  private cachedWidth?: number;
  private cachedLines?: string[];
  private _focused = false;

  get focused(): boolean {
    return this._focused;
  }

  set focused(value: boolean) {
    this._focused = value;
    this.editor.focused = value;
  }

  constructor(
    chunks: ResponseChunk[],
    tui: TUI,
    styles: ChunkReviewStyles,
    onDone: (result: string | null) => void,
  ) {
    this.chunks = chunks;
    this.comments = chunks.map(() => "");
    this.tui = tui;
    this.styles = styles;
    this.onDone = onDone;

    const editorTheme: EditorTheme = {
      borderColor: this.styles.border,
      selectList: {
        selectedBg: this.styles.accent,
        matchHighlight: this.styles.accent,
        itemSecondary: this.styles.muted,
      },
    };

    this.editor = new Editor(tui, editorTheme);
    this.editor.disableSubmit = true;
    this.editor.onChange = () => {
      this.invalidate();
      this.tui.requestRender();
    };

    this.preview = new Markdown(
      this.chunks[0]?.body ?? "",
      0,
      0,
      getMarkdownTheme(),
    );
  }

  private currentChunk(): ResponseChunk {
    return this.chunks[this.currentIndex];
  }

  private saveCurrentComment(): void {
    this.comments[this.currentIndex] = this.editor.getText();
  }

  private navigateTo(index: number): void {
    if (index < 0 || index >= this.chunks.length) return;
    this.saveCurrentComment();
    this.currentIndex = index;
    this.editor.setText(this.comments[index] || "");
    this.preview.setText(this.currentChunk().body || "");
    this.invalidate();
  }

  private submit(): void {
    this.saveCurrentComment();
    this.onDone(
      buildChunkCommentPrompt(this.chunks, this.comments)?.prompt ?? "",
    );
  }

  private cancel(): void {
    this.onDone(null);
  }

  private kindStyle(kind: ChunkKind): (text: string) => string {
    if (kind === "code") return this.styles.accent;
    if (kind === "warning") return this.styles.warning;
    if (kind === "next-steps") return this.styles.success;
    return this.styles.muted;
  }

  private kindBadge(chunk: ResponseChunk): string {
    return this.kindStyle(chunk.kind)(`[${formatKindLabel(chunk.kind)}]`);
  }

  private priorityBadge(chunk: ResponseChunk): string {
    if (chunk.priority !== "high") return "";
    return this.styles.error("[HIGH]");
  }

  invalidate(): void {
    this.cachedWidth = undefined;
    this.cachedLines = undefined;
    this.preview.invalidate();
  }

  handleInput(data: string): void {
    if (this.showingConfirmation) {
      if (matchesKey(data, Key.enter) || data.toLowerCase() === "y") {
        this.submit();
        return;
      }
      if (
        matchesKey(data, Key.escape) ||
        matchesKey(data, Key.ctrl("c")) ||
        data.toLowerCase() === "n"
      ) {
        this.showingConfirmation = false;
        this.invalidate();
        this.tui.requestRender();
        return;
      }
      return;
    }

    if (matchesKey(data, Key.escape) || matchesKey(data, Key.ctrl("c"))) {
      this.cancel();
      return;
    }

    if (matchesKey(data, Key.tab) || matchesKey(data, Key.right)) {
      if (this.currentIndex < this.chunks.length - 1) {
        this.navigateTo(this.currentIndex + 1);
        this.tui.requestRender();
      }
      return;
    }

    if (matchesKey(data, Key.shift("tab")) || matchesKey(data, Key.left)) {
      if (this.currentIndex > 0) {
        this.navigateTo(this.currentIndex - 1);
        this.tui.requestRender();
      }
      return;
    }

    if (matchesKey(data, Key.up) && this.editor.getText() === "") {
      if (this.currentIndex > 0) {
        this.navigateTo(this.currentIndex - 1);
        this.tui.requestRender();
        return;
      }
    }

    if (matchesKey(data, Key.down) && this.editor.getText() === "") {
      if (this.currentIndex < this.chunks.length - 1) {
        this.navigateTo(this.currentIndex + 1);
        this.tui.requestRender();
        return;
      }
    }

    if (matchesKey(data, Key.enter) && !matchesKey(data, Key.shift("enter"))) {
      this.saveCurrentComment();
      if (this.currentIndex < this.chunks.length - 1) {
        this.navigateTo(this.currentIndex + 1);
      } else {
        this.showingConfirmation = true;
      }
      this.invalidate();
      this.tui.requestRender();
      return;
    }

    this.editor.handleInput(data);
    this.invalidate();
    this.tui.requestRender();
  }

  render(width: number): string[] {
    if (this.cachedLines && this.cachedWidth === width) {
      return this.cachedLines;
    }

    const lines: string[] = [];
    const boxWidth = Math.min(Math.max(20, width - 4), 140);
    const contentWidth = boxWidth - 4;

    const horizontalLine = (count: number) => "─".repeat(Math.max(0, count));

    const boxLine = (content: string, leftPad: number = 2): string => {
      const paddedContent = " ".repeat(leftPad) + content;
      const contentLen = visibleWidth(paddedContent);
      const rightPad = Math.max(0, boxWidth - contentLen - 2);
      return (
        this.styles.border("│") +
        paddedContent +
        " ".repeat(rightPad) +
        this.styles.border("│")
      );
    };

    const emptyBoxLine = (): string =>
      this.styles.border("│") +
      " ".repeat(Math.max(0, boxWidth - 2)) +
      this.styles.border("│");

    const padToWidth = (line: string): string => {
      const len = visibleWidth(line);
      return line + " ".repeat(Math.max(0, width - len));
    };

    const chunk = this.currentChunk();
    const currentComment = (
      this.comments[this.currentIndex] || this.editor.getText()
    ).trim();
    const lineMeta =
      chunk.startLine && chunk.endLine
        ? `lines ${chunk.startLine}-${chunk.endLine}`
        : `${getLineCount(chunk.body)} lines`;

    lines.push(
      padToWidth(this.styles.border("╭" + horizontalLine(boxWidth - 2) + "╮")),
    );
    lines.push(
      padToWidth(
        boxLine(
          `${this.styles.accent(this.styles.bold("Chunk review"))} ${this.styles.dim(`(${this.currentIndex + 1}/${this.chunks.length})`)}`,
        ),
      ),
    );
    lines.push(
      padToWidth(this.styles.border("├" + horizontalLine(boxWidth - 2) + "┤")),
    );

    const progressParts: string[] = [];
    for (let i = 0; i < this.chunks.length; i++) {
      const hasComment = (this.comments[i]?.trim() || "").length > 0;
      const current = i === this.currentIndex;
      if (current) {
        progressParts.push(this.styles.accent("●"));
      } else if (hasComment) {
        progressParts.push(this.styles.success("●"));
      } else {
        progressParts.push(this.styles.dim("○"));
      }
    }
    lines.push(padToWidth(boxLine(progressParts.join(" "))));
    lines.push(padToWidth(emptyBoxLine()));

    const titleLine = [
      this.kindBadge(chunk),
      this.priorityBadge(chunk),
      this.styles.bold(chunk.title),
    ]
      .filter(Boolean)
      .join(" ");
    for (const line of wrapTextWithAnsi(titleLine, contentWidth)) {
      lines.push(padToWidth(boxLine(line)));
    }

    const metaLine = this.styles.dim(
      `${lineMeta} · ${chunk.body.length} chars · ${currentComment ? "comment added" : "no comment yet"}`,
    );
    lines.push(padToWidth(boxLine(truncateToWidth(metaLine, contentWidth))));
    lines.push(padToWidth(emptyBoxLine()));

    lines.push(padToWidth(boxLine(this.styles.bold("Preview:"))));
    for (const line of this.preview.render(contentWidth)) {
      lines.push(padToWidth(boxLine(line)));
    }

    lines.push(padToWidth(emptyBoxLine()));
    lines.push(padToWidth(boxLine(this.styles.bold(""))));

    const editorWidth = Math.max(4, contentWidth - 4);
    const editorLines = this.editor.render(editorWidth);
    for (let i = 1; i < editorLines.length - 1; i++) {
      lines.push(padToWidth(boxLine(editorLines[i])));
    }

    lines.push(padToWidth(emptyBoxLine()));
    lines.push(
      padToWidth(this.styles.border("├" + horizontalLine(boxWidth - 2) + "┤")),
    );

    if (this.showingConfirmation) {
      const confirmMsg = `${this.styles.warning("Send chunk comments?")} ${this.styles.dim("(Enter/y confirm, Esc/n back)")}`;
      lines.push(
        padToWidth(boxLine(truncateToWidth(confirmMsg, contentWidth))),
      );
    } else {
      const controls = `${this.styles.dim("Tab/→/Enter")} next · ${this.styles.dim("Shift+Tab/←")} prev · ${this.styles.dim("Shift+Enter")} newline · ${this.styles.dim("Esc")} cancel`;
      lines.push(padToWidth(boxLine(truncateToWidth(controls, contentWidth))));
    }

    lines.push(
      padToWidth(this.styles.border("╰" + horizontalLine(boxWidth - 2) + "╯")),
    );

    this.cachedWidth = width;
    this.cachedLines = lines;
    return lines;
  }
}

export default function (pi: ExtensionAPI) {
  const chunkHandler = async (ctx: ExtensionContext) => {
    if (!ctx.hasUI) {
      ctx.ui.notify("chunk requires interactive mode", "error");
      return;
    }

    const lastAssistantMessage = getLastAssistantMessage(ctx);
    if (!lastAssistantMessage) {
      return;
    }

    const preparation = await prepareChunks(ctx, lastAssistantMessage);
    if (preparation === null) {
      ctx.ui.notify("Cancelled", "info");
      return;
    }

    if (preparation.chunks.length === 0) {
      ctx.ui.notify("Nothing to chunk in the last message", "info");
      return;
    }

    if (preparation.cached) {
      ctx.ui.notify(
        `Using cached chunk plan from ${preparation.modelId}`,
        "info",
      );
    } else if (preparation.method === "fallback" && preparation.reason) {
      ctx.ui.notify(preparation.reason, "warning");
    }

    const result = await ctx.ui.custom<string | null>(
      (tui, theme, _kb, done) => {
        const styles: ChunkReviewStyles = {
          border: (text) => theme.fg("borderMuted", text),
          dim: (text) => theme.fg("dim", text),
          accent: (text) => theme.fg("accent", text),
          success: (text) => theme.fg("success", text),
          warning: (text) => theme.fg("warning", text),
          error: (text) => theme.fg("error", text),
          muted: (text) => theme.fg("muted", text),
          bold: (text) => theme.bold(text),
        };

        return new ChunkReviewComponent(preparation.chunks, tui, styles, done);
      },
    );

    if (result === null) {
      ctx.ui.notify("Cancelled", "info");
      return;
    }

    if (result.trim().length === 0) {
      ctx.ui.notify("No chunk comments added", "info");
      return;
    }

    pi.sendMessage(
      {
        customType: "chunk-comments",
        content: result,
        display: false,
      },
      { triggerTurn: true },
    );

    ctx.ui.notify("Chunk comments sent", "success");
  };

  pi.registerCommand("chunk", {
    description:
      "Review the last assistant response in semantic chunks and send comments",
    handler: async (_args, ctx) => chunkHandler(ctx),
  });

  pi.registerShortcut("ctrl+,", {
    description: "Review the last assistant response in semantic chunks",
    handler: chunkHandler,
  });
}
