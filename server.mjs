import { createServer } from 'node:http';
import { readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const SOURCES_DIR = path.join(ROOT, 'data', 'sources');

await loadDotEnv();

const PORT = Number(process.env.PORT || 8000);
const GROQ_MODEL = process.env.GROQ_MODEL || 'openai/gpt-oss-20b';
const CHUNK_CHARS = 1400;
const CHUNK_OVERLAP = 220;
const STOP_WORDS = new Set(('a an and are as at be been being but by can could did do does for from had has have he her hers him his how i if in into is it its may me might more most my no nor not of on or our she should so than that the their them then there these they this those to up us was we were what when where which who why will with would you your').split(' '));
const THEME_TERMS = {
  duty: ['duty', 'dharma', 'righteousness', 'obligation', 'virtue', 'rightful'],
  dharma: ['dharma', 'duty', 'righteousness', 'virtue', 'obligation'],
  leadership: ['leadership', 'king', 'ruler', 'governance', 'counsel', 'kingdom'],
  justice: ['justice', 'just', 'righteousness', 'dharma', 'law', 'fairness'],
  grief: ['grief', 'sorrow', 'lament', 'mourning', 'pain', 'tears'],
  loyalty: ['loyalty', 'faithful', 'devotion', 'friendship', 'allegiance'],
  forgiveness: ['forgiveness', 'pardon', 'mercy', 'compassion', 'forgive'],
};

const corpus = { docs: [], postings: new Map(), averageLength: 0, sourceFiles: [] };

async function loadDotEnv() {
  try {
    const content = await readFile(path.join(ROOT, '.env'), 'utf8');
    for (const line of content.split(/\r?\n/)) {
      const match = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$/);
      if (!match || match[1] in process.env) continue;
      let value = match[2].trim();
      if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) value = value.slice(1, -1);
      process.env[match[1]] = value;
    }
  } catch (error) { if (error.code !== 'ENOENT') throw error; }
}

function tokenize(text) {
  return (text.toLocaleLowerCase('en').match(/[\p{L}\p{N}]+/gu) || []).filter(token => token.length > 1 && !STOP_WORDS.has(token));
}

function splitText(text) {
  const normalized = text.replace(/\s+/gu, ' ').trim();
  if (!normalized) return [];
  const chunks = [];
  let start = 0;
  while (start < normalized.length) {
    let end = Math.min(start + CHUNK_CHARS, normalized.length);
    if (end < normalized.length) {
      const boundary = normalized.lastIndexOf(' ', end);
      if (boundary > start + CHUNK_CHARS / 2) end = boundary;
    }
    const chunk = normalized.slice(start, end).trim();
    if (chunk) chunks.push(chunk);
    if (end >= normalized.length) break;
    start = Math.max(end - CHUNK_OVERLAP, start + 1);
  }
  return chunks;
}

function expandQuery(question) {
  const original = tokenize(question);
  const expanded = [...original];
  for (const term of original) {
    if (THEME_TERMS[term]) expanded.push(...THEME_TERMS[term]);
  }
  return [...new Set(expanded)];
}

function addToIndex(source, text) {
  const chunks = splitText(text);
  for (let i = 0; i < chunks.length; i++) {
    const terms = tokenize(chunks[i]);
    const frequencies = new Map();
    for (const term of terms) frequencies.set(term, (frequencies.get(term) || 0) + 1);
    const docIndex = corpus.docs.length;
    corpus.docs.push({ source, chunk: i + 1, text: chunks[i], length: terms.length, frequencies });
    for (const term of frequencies.keys()) {
      if (!corpus.postings.has(term)) corpus.postings.set(term, new Map());
      corpus.postings.get(term).set(docIndex, frequencies.get(term));
    }
  }
  return chunks.length;
}

async function loadCorpus() {
  const names = (await readdir(SOURCES_DIR)).filter(name => /^ganguli_volume_.*\.txt$/i.test(name)).sort();
  for (const name of names) {
    const text = await readFile(path.join(SOURCES_DIR, name), 'utf8');
    addToIndex(name, text);
    corpus.sourceFiles.push(name);
  }
  corpus.averageLength = corpus.docs.length
    ? corpus.docs.reduce((sum, doc) => sum + doc.length, 0) / corpus.docs.length
    : 0;
}

function searchCorpus(question, topK = 5) {
  const terms = expandQuery(question);
  if (!terms.length || !corpus.docs.length) return [];
  const scores = new Map();
  const totalDocs = corpus.docs.length;
  const k1 = 1.5;
  const b = 0.75;
  for (const term of terms) {
    const posting = corpus.postings.get(term);
    if (!posting) continue;
    const df = posting.size;
    const idf = Math.log(1 + (totalDocs - df + 0.5) / (df + 0.5));
    for (const [docIndex, frequency] of posting) {
      const doc = corpus.docs[docIndex];
      const denominator = frequency + k1 * (1 - b + b * doc.length / Math.max(corpus.averageLength, 1));
      scores.set(docIndex, (scores.get(docIndex) || 0) + idf * frequency * (k1 + 1) / denominator);
    }
  }
  return [...scores.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, topK)
    .map(([docIndex, score]) => ({ passage: corpus.docs[docIndex], score }));
}

function send(res, status, body, type = 'application/json; charset=utf-8') {
  res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store' });
  res.end(type.startsWith('application/json') ? JSON.stringify(body) : body);
}

async function readBody(req, limit = 64 * 1024) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw Object.assign(new Error('Request body is too large.'), { status: 413 });
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

async function groqAnswer(question, history = []) {
  const apiKey = process.env.GROQ_API_KEY;
  if (!apiKey || apiKey.startsWith('replace_with_')) throw Object.assign(new Error('Set a newly rotated GROQ_API_KEY in .env to chat.'), { status: 503 });
  const matches = searchCorpus(question, 5);
  const sources = matches.map(({ passage, score }, i) => ({
    id: i + 1, source: passage.source, chunk: passage.chunk,
    score: Number(score.toFixed(4)), text: passage.text,
  }));
  const context = sources.length
    ? sources.map(ref => `[${ref.id}] ${ref.source}, chunk ${ref.chunk}\n${ref.text}`).join('\n\n')
    : 'No passage in the included corpus matched the query terms.';
  const recentHistory = Array.isArray(history)
    ? history.filter(item => ['user', 'assistant'].includes(item.role) && typeof item.content === 'string')
      .slice(-6).map(item => ({ role: item.role, content: item.content.slice(0, 2000) }))
    : [];
  const response = await fetch('https://api.groq.com/openai/v1/chat/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json', authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({
      model: GROQ_MODEL,
      temperature: 0.2,
      messages: [
        { role: 'system', content: 'You are a Mahabharata guide. Use the supplied source passages for claims about the epic. Cite factual claims with [1], [2], etc. If the retrieved passages do not support an answer, say so and ask a short follow-up or offer search terms. You may answer general conversational questions, but distinguish them from source-grounded claims. Do not invent quotations.' },
        ...recentHistory,
        { role: 'user', content: `Question: ${question}\n\nRetrieved Mahabharata passages:\n\n${context}` },
      ],
    }),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(data.error?.message || `Groq request failed (${response.status}).`), { status: 502 });
  return {
    answer: data.choices?.[0]?.message?.content || 'No answer returned.',
    sources,
  };
}

async function handle(req, res) {
  const url = new URL(req.url, `http://${req.headers.host || '127.0.0.1'}`);
  try {
    if (req.method === 'GET' && url.pathname === '/') {
      return send(res, 200, await readFile(path.join(ROOT, 'static', 'index.html'), 'utf8'), 'text/html; charset=utf-8');
    }
    if (req.method === 'GET' && url.pathname === '/api/status') {
      return send(res, 200, {
        source_files: corpus.sourceFiles.length,
        passages: corpus.docs.length,
        groq_model: GROQ_MODEL,
        groq_configured: Boolean(process.env.GROQ_API_KEY && !process.env.GROQ_API_KEY.startsWith('replace_with_')),
        retrieval: 'BM25 keyword search; preloaded from bundled texts',
        storage: 'index and passages in memory; rebuilt automatically at server startup',
      });
    }
    if (req.method === 'POST' && url.pathname === '/api/ask') {
      const body = await readBody(req);
      const request = JSON.parse(body.toString('utf8'));
      const question = String(request.question || '').trim();
      if (question.length < 1 || question.length > 2000) throw Object.assign(new Error('Message must be between 1 and 2000 characters.'), { status: 400 });
      return send(res, 200, await groqAnswer(question, request.history));
    }
    return send(res, 404, { detail: 'Not found.' });
  } catch (error) {
    return send(res, error.status || 500, { detail: error.message || 'Unexpected server error.' });
  }
}

await loadCorpus();
const server = createServer(handle);
server.listen(PORT, '127.0.0.1', () => {
  process.stdout.write(`Mahabharata chat ready: http://127.0.0.1:${PORT}\nPreloaded ${corpus.docs.length} passages from ${corpus.sourceFiles.length} bundled volumes.\n`);
});
