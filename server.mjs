import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

if (!process.env.GEMINI_API_KEY && typeof process.loadEnvFile === 'function') {
  try {
    process.loadEnvFile();
  } catch {
    // .env file is optional; secrets are provided via process.env
  }
}

function parseArgs(argv) {
  const lifecycle = process.env.npm_lifecycle_event || '';
  const hasProdFlag = argv.includes('--prod');
  const isProd =
    hasProdFlag ||
    lifecycle === 'start' ||
    lifecycle === 'preview' ||
    (process.env.NODE_ENV === 'production' && lifecycle !== 'dev');

  let port = null;
  let host = null;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--prod') {
      continue;
    } else if (arg === '--port' && argv[i + 1]) {
      const parsed = Number(argv[++i]);
      if (Number.isInteger(parsed) && parsed > 0 && parsed <= 65535) {
        port = parsed;
      }
    } else if (arg.startsWith('--port=')) {
      const parsed = Number(arg.slice('--port='.length));
      if (Number.isInteger(parsed) && parsed > 0 && parsed <= 65535) {
        port = parsed;
      }
    } else if (arg === '--host' && argv[i + 1]) {
      host = argv[++i];
    } else if (arg.startsWith('--host=')) {
      host = arg.slice('--host='.length);
    } else if (!arg.startsWith('-')) {
      const numeric = Number(arg);
      if (port === null && Number.isInteger(numeric) && numeric > 0 && numeric <= 65535) {
        port = numeric;
      } else if (host === null && arg && arg !== 'true' && arg !== 'false') {
        host = arg;
      }
    }
  }

  if (port === null) {
    const npmPort = Number(process.env.npm_config_port);
    if (Number.isInteger(npmPort) && npmPort > 0 && npmPort <= 65535) {
      port = npmPort;
    } else if (isProd) {
      const envPort = Number(process.env.PORT);
      port = Number.isInteger(envPort) && envPort > 0 && envPort <= 65535 ? envPort : 3000;
    } else {
      port = 3000;
    }
  }

  if (!host) {
    const candidates = [process.env.HOST, process.env.npm_config_host];
    host = candidates.find((h) => typeof h === 'string' && h.trim() && h !== 'true' && h !== 'false') || '0.0.0.0';
  }

  return { port, host, isProd };
}

const { port: PORT, host: HOST, isProd: IS_PROD } = parseArgs(process.argv.slice(2));

let aiClient = null;
function getAI() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return null;
  }
  if (!aiClient) {
    aiClient = new GoogleGenAI({ apiKey });
  }
  return aiClient;
}

const CACHE_TTL_MS = 24 * 60 * 60 * 1000;
const MAX_CACHE_ENTRIES = 1000;
const aiResponseCache = new Map();

function getCachedValue(key) {
  const entry = aiResponseCache.get(key);
  if (!entry) return null;
  if (Date.now() - entry.timestamp > CACHE_TTL_MS) {
    aiResponseCache.delete(key);
    return null;
  }
  // Refresh LRU order
  aiResponseCache.delete(key);
  aiResponseCache.set(key, entry);
  return entry.value;
}

function setCachedValue(key, value) {
  if (aiResponseCache.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = aiResponseCache.keys().next().value;
    if (oldestKey !== undefined) {
      aiResponseCache.delete(oldestKey);
    }
  }
  aiResponseCache.set(key, { value, timestamp: Date.now() });
}

function isQuotaOrUnavailableError(err) {
  const status = err?.status ?? err?.statusCode ?? err?.code;
  if (status === 429 || status === 503 || status === 404) {
    return true;
  }
  const msg = String(err?.message || err || '').toLowerCase();
  return (
    msg.includes('429') ||
    msg.includes('resource_exhausted') ||
    msg.includes('quota') ||
    msg.includes('rate limit') ||
    msg.includes('overloaded') ||
    msg.includes('unavailable') ||
    msg.includes('not_found') ||
    msg.includes('is not found') ||
    msg.includes('api key')
  );
}

async function generateWithFallback(ai, candidates) {
  let lastError = null;
  for (const candidate of candidates) {
    try {
      const response = await ai.models.generateContent(candidate);
      return response;
    } catch (err) {
      lastError = err;
      if (isQuotaOrUnavailableError(err)) {
        continue;
      }
      throw err;
    }
  }
  throw lastError || new Error('All Gemini model candidates failed');
}

const LANGUAGE_MAP = {
  en: 'English',
  fr: 'French',
  es: 'Spanish',
  zh: 'Chinese',
  ar: 'Arabic',
  hi: 'Hindi',
  ja: 'Japanese',
};

const BATCH_LANGUAGE_MAP = {
  fr: 'French',
  es: 'Spanish',
  zh: 'Chinese (Simplified)',
  ar: 'Arabic',
  hi: 'Hindi',
  ja: 'Japanese',
};

function resolveTargetLanguage(rawLang) {
  if (typeof rawLang !== 'string') return 'English';
  const normalized = rawLang.trim().toLowerCase();
  const baseCode = normalized.split(/[-_]/)[0];
  return LANGUAGE_MAP[baseCode] || 'English';
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

const MAX_BODY_BYTES = 256 * 1024;
function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let totalBytes = 0;
    const chunks = [];

    req.on('data', (chunk) => {
      totalBytes += chunk.length;
      if (totalBytes > MAX_BODY_BYTES) {
        const err = new Error('Payload too large');
        err.statusCode = 413;
        req.destroy(err);
        reject(err);
        return;
      }
      chunks.push(chunk);
    });

    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf8');
        if (!raw.trim()) {
          resolve({});
          return;
        }
        const parsed = JSON.parse(raw);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          const err = new Error('Request body must be a JSON object');
          err.statusCode = 400;
          reject(err);
          return;
        }
        resolve(parsed);
      } catch {
        const err = new Error('Invalid JSON body');
        err.statusCode = 400;
        reject(err);
      }
    });

    req.on('error', (err) => {
      reject(err);
    });
  });
}

function sanitizeHttpUrl(rawUri) {
  if (typeof rawUri !== 'string') return null;
  try {
    const parsed = new URL(rawUri);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.toString();
    }
    return null;
  } catch {
    return null;
  }
}

async function handleLearnMore(req, res) {
  const body = await readJsonBody(req);
  const rawName = body.monarchName;
  if (typeof rawName !== 'string' || !rawName.trim() || rawName.length > 120) {
    return sendJson(res, 400, { error: 'Invalid monarchName' });
  }
  const monarchName = rawName.replace(/[\r\n\t]+/g, ' ').trim();
  const targetLanguage = resolveTargetLanguage(body.language);
  const cacheKey = `learn-more:${monarchName.toLowerCase()}:${targetLanguage}`;

  const cached = getCachedValue(cacheKey);
  if (cached) {
    return sendJson(res, 200, cached);
  }

  const ai = getAI();
  if (!ai) {
    return sendJson(res, 200, {
      text: '',
      sources: [],
      fallback: true,
      reason: 'not_configured',
    });
  }

  const prompt = `Search the internet for information about the British monarch ${monarchName}.
Write a brief history about them in an engaging and accessible tone. Focus on their rise to power, key events during their reign, and their legacy. Keep it concise, around 3-4 paragraphs.

CRITICAL INSTRUCTION: You must translate the information you find on the internet on the fly and write your ENTIRE final response in ${targetLanguage}.`;

  try {
    const response = await generateWithFallback(ai, [
      {
        model: 'gemini-2.5-flash',
        contents: prompt,
        config: { tools: [{ googleSearch: {} }] },
      },
      {
        model: 'gemini-3-flash-preview',
        contents: prompt,
        config: { tools: [{ googleSearch: {} }] },
      },
      {
        model: 'gemini-2.5-flash',
        contents: prompt,
      },
      {
        model: 'gemini-2.5-flash-lite',
        contents: prompt,
      },
      {
        model: 'gemini-2.0-flash',
        contents: prompt,
      },
    ]);

    const groundingChunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks;
    const rawSources = (Array.isArray(groundingChunks) ? groundingChunks : [])
      .map((chunk) => chunk?.web)
      .map((web) => {
        if (!web || typeof web.title !== 'string') return null;
        const safeUri = sanitizeHttpUrl(web.uri);
        if (!safeUri) return null;
        return { uri: safeUri, title: web.title.trim() };
      })
      .filter(Boolean);

    const uniqueSources = Array.from(new Map(rawSources.map((item) => [item.uri, item])).values());
    const result = {
      text: response.text || '',
      sources: uniqueSources,
      fallback: false,
    };

    if (result.text) {
      setCachedValue(cacheKey, result);
    }

    return sendJson(res, 200, result);
  } catch (err) {
    if (isQuotaOrUnavailableError(err)) {
      console.warn(`[AI Fallback] POST /api/gemini/learn-more unavailable for ${monarchName} (${targetLanguage}): quota or model unavailable.`);
      return sendJson(res, 200, {
        text: '',
        sources: [],
        fallback: true,
        reason: 'quota_exceeded',
      });
    }
    throw err;
  }
}

async function handleTranslateText(req, res) {
  const body = await readJsonBody(req);
  const rawText = body.text;
  if (typeof rawText !== 'string' || !rawText.trim() || rawText.length > 30000) {
    return sendJson(res, 400, { error: 'Invalid text' });
  }
  const targetLanguage = resolveTargetLanguage(body.language);
  const cacheKey = `translate-text:${targetLanguage}:${rawText}`;

  const cached = getCachedValue(cacheKey);
  if (cached) {
    return sendJson(res, 200, cached);
  }

  const ai = getAI();
  if (!ai) {
    return sendJson(res, 200, {
      text: '',
      fallback: true,
      reason: 'not_configured',
    });
  }

  const prompt = `Translate the following text into ${targetLanguage}. Maintain the original formatting and tone.\n\n${rawText}`;

  try {
    const response = await generateWithFallback(ai, [
      { model: 'gemini-2.5-flash', contents: prompt },
      { model: 'gemini-2.5-flash-lite', contents: prompt },
      { model: 'gemini-3-flash-preview', contents: prompt },
      { model: 'gemini-2.0-flash', contents: prompt },
    ]);

    const result = {
      text: response.text || '',
      fallback: false,
    };
    if (result.text) {
      setCachedValue(cacheKey, result);
    }
    return sendJson(res, 200, result);
  } catch (err) {
    if (isQuotaOrUnavailableError(err)) {
      console.warn(`[AI Fallback] POST /api/gemini/translate-text unavailable (${targetLanguage}): quota or model unavailable.`);
      return sendJson(res, 200, {
        text: '',
        fallback: true,
        reason: 'quota_exceeded',
      });
    }
    throw err;
  }
}

async function handleTranslateBatch(req, res) {
  const body = await readJsonBody(req);
  const { texts, targetLangCode } = body;

  if (!Array.isArray(texts) || texts.length === 0 || texts.length > 100) {
    return sendJson(res, 400, { error: 'texts must be a non-empty array of at most 100 items' });
  }

  const validTexts = [];
  for (const item of texts) {
    if (typeof item !== 'string' || item.length > 2000) {
      return sendJson(res, 400, { error: 'Each text item must be a string up to 2000 characters' });
    }
    if (item.trim()) {
      validTexts.push(item);
    }
  }

  if (validTexts.length === 0) {
    return sendJson(res, 200, { translations: {} });
  }

  const langCode = typeof targetLangCode === 'string' ? targetLangCode.trim().toLowerCase().split(/[-_]/)[0] : 'en';
  if (langCode === 'en') {
    const identity = {};
    validTexts.forEach((txt) => {
      identity[txt] = txt;
    });
    return sendJson(res, 200, { translations: identity });
  }

  const targetLangName = BATCH_LANGUAGE_MAP[langCode];
  if (!targetLangName) {
    return sendJson(res, 400, { error: 'Unsupported targetLangCode' });
  }

  const translations = {};
  const uncachedTexts = [];
  for (const orig of validTexts) {
    const cachedItem = getCachedValue(`translate-item:${langCode}:${orig}`);
    if (cachedItem) {
      translations[orig] = cachedItem;
    } else {
      uncachedTexts.push(orig);
    }
  }

  if (uncachedTexts.length === 0) {
    return sendJson(res, 200, { translations });
  }

  const ai = getAI();
  if (!ai) {
    return sendJson(res, 200, { translations, fallback: true, reason: 'not_configured' });
  }

  const prompt = `You are a professional historical translator.
Translate each of the following historical statements or notes into natural, elegant, and grammatically accurate ${targetLangName}.
Preserve historical names and dates accurately.
Input is a JSON array of English strings.
Output MUST be a valid JSON object mapping each exact English string key to its ${targetLangName} translated value.

${JSON.stringify(uncachedTexts, null, 2)}`;

  try {
    const response = await generateWithFallback(ai, [
      {
        model: 'gemini-2.5-flash',
        contents: prompt,
        config: { responseMimeType: 'application/json' },
      },
      {
        model: 'gemini-2.5-flash-lite',
        contents: prompt,
        config: { responseMimeType: 'application/json' },
      },
      {
        model: 'gemini-3-flash-preview',
        contents: prompt,
        config: { responseMimeType: 'application/json' },
      },
      {
        model: 'gemini-2.0-flash',
        contents: prompt,
        config: { responseMimeType: 'application/json' },
      },
    ]);

    let rawJson = (response.text || '').trim();
    if (rawJson.startsWith('```')) {
      rawJson = rawJson.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
    }

    const parsed = JSON.parse(rawJson);
    if (Array.isArray(parsed)) {
      uncachedTexts.forEach((orig, idx) => {
        if (parsed[idx] !== undefined && parsed[idx] !== null) {
          const val = String(parsed[idx]);
          translations[orig] = val;
          setCachedValue(`translate-item:${langCode}:${orig}`, val);
        }
      });
    } else if (parsed && typeof parsed === 'object') {
      for (const orig of uncachedTexts) {
        if (Object.prototype.hasOwnProperty.call(parsed, orig) && parsed[orig] != null) {
          const val = String(parsed[orig]);
          translations[orig] = val;
          setCachedValue(`translate-item:${langCode}:${orig}`, val);
        }
      }
    }

    return sendJson(res, 200, { translations });
  } catch (err) {
    if (isQuotaOrUnavailableError(err)) {
      console.warn(`[AI Fallback] POST /api/gemini/translate-batch unavailable (${langCode}): quota or model unavailable.`);
      return sendJson(res, 200, {
        translations,
        fallback: true,
        reason: 'quota_exceeded',
      });
    }
    throw err;
  }
}

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.ico': 'image/x-icon',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.txt': 'text/plain; charset=utf-8',
};

function serveStaticDist(req, res, distDir) {
  const urlPath = (req.url || '/').split('?')[0];
  let decodedPath;
  try {
    decodedPath = decodeURIComponent(urlPath);
  } catch {
    res.writeHead(400);
    res.end('Bad request');
    return;
  }

  const relativePath = decodedPath.replace(/^\/+/, '');
  let targetPath = path.resolve(distDir, relativePath || 'index.html');

  if (targetPath !== distDir && !targetPath.startsWith(distDir + path.sep)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  if (!fs.existsSync(targetPath) || fs.statSync(targetPath).isDirectory()) {
    targetPath = path.join(distDir, 'index.html');
  }

  if (!fs.existsSync(targetPath)) {
    res.writeHead(404);
    res.end('Build output not found. Run npm run build.');
    return;
  }

  const ext = path.extname(targetPath).toLowerCase();
  const contentType = MIME_TYPES[ext] || 'application/octet-stream';
  const cacheControl =
    ext === '.html' ? 'no-cache' : decodedPath.startsWith('/assets/') ? 'public, max-age=31536000, immutable' : 'public, max-age=3600';

  res.writeHead(200, {
    'Content-Type': contentType,
    'Cache-Control': cacheControl,
  });
  fs.createReadStream(targetPath).pipe(res);
}

async function handleApiRoute(req, res) {
  const pathname = (req.url || '/').split('?')[0];

  try {
    if (req.method === 'GET' && pathname === '/api/health') {
      return sendJson(res, 200, {
        status: 'ok',
        aiConfigured: Boolean(process.env.GEMINI_API_KEY),
      });
    }

    if (req.method === 'POST' && pathname === '/api/gemini/learn-more') {
      return await handleLearnMore(req, res);
    }

    if (req.method === 'POST' && pathname === '/api/gemini/translate-text') {
      return await handleTranslateText(req, res);
    }

    if (req.method === 'POST' && pathname === '/api/gemini/translate-batch') {
      return await handleTranslateBatch(req, res);
    }

    return sendJson(res, 404, { error: 'API endpoint not found' });
  } catch (err) {
    const statusCode = err?.statusCode || 500;
    const message = statusCode < 500 ? err.message : 'Failed to process AI request';
    console.error(`[API Error] ${req.method} ${pathname}:`, err?.message || 'Unknown error');
    if (!res.headersSent) {
      return sendJson(res, statusCode, { error: message });
    }
  }
}

async function startServer() {
  const distDir = path.resolve(__dirname, 'dist');
  let vite = null;

  const server = http.createServer(async (req, res) => {
    const pathname = (req.url || '/').split('?')[0];

    if (pathname.startsWith('/api/')) {
      await handleApiRoute(req, res);
      return;
    }

    if (IS_PROD) {
      serveStaticDist(req, res, distDir);
      return;
    }

    if (vite) {
      vite.middlewares(req, res, (err) => {
        if (err) {
          console.error('[Vite Middleware Error]', err?.message || err);
          if (!res.headersSent) {
            res.writeHead(500);
            res.end('Internal server error');
          }
        }
      });
    } else {
      res.writeHead(503);
      res.end('Server initializing...');
    }
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: { server },
      },
      appType: 'spa',
    });
  }

  let isShuttingDown = false;
  const shutdown = async () => {
    if (isShuttingDown) return;
    isShuttingDown = true;
    const forceExitTimer = setTimeout(() => process.exit(0), 2000);
    forceExitTimer.unref();

    try {
      if (vite) {
        await vite.close();
      }
    } catch {
      // Ignore Vite close errors during shutdown
    }

    server.close(() => {
      process.exit(0);
    });
  };

  process.on('SIGTERM', shutdown);
  process.on('SIGINT', shutdown);

  server.on('error', (err) => {
    console.error(`Server error on ${HOST}:${PORT}:`, err?.message || err);
    process.exit(1);
  });

  server.listen(PORT, HOST, () => {
    console.log(`Server running in ${IS_PROD ? 'production' : 'development'} mode at http://${HOST}:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err?.message || err);
  process.exit(1);
});
