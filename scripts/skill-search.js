#!/usr/bin/env node
/**
 * skill-search.js — Semantic skill finder for agent-skills.
 *
 * Uses OpenAI-compatible text embeddings to match free-form user prompts
 * against the skill catalog. Results are ranked by cosine similarity.
 *
 * Usage:
 *   node scripts/skill-search.js "design a REST API"
 *   node scripts/skill-search.js --update-embeddings
 *   node scripts/skill-search.js --api-key sk-... "deploy to production"
 *   OPENAI_API_KEY=sk-... node scripts/skill-search.js "add tests"
 *
 * Flags:
 *   --update-embeddings   Recompute and cache all skill embeddings
 *   --api-key <key>       OpenAI API key (defaults to OPENAI_API_KEY env)
 *   --base-url <url>      OpenAI-compatible API base (default: https://api.openai.com/v1)
 *   --model <name>        Embedding model (default: text-embedding-3-small)
 *   --top-k <n>           Number of results to show (default: 5)
 *   --min-score <float>   Minimum similarity threshold (default: 0.2)
 *
 * Exit codes: 0 = results found, 1 = no results or error
 */

'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const SKILLS_DIR = path.join(ROOT, 'skills');
const CACHE_FILE = path.join(ROOT, 'evals', 'embeddings.json');

const DEFAULT_MODEL = 'text-embedding-3-small';
const DEFAULT_BASE_URL = 'https://api.openai.com/v1';
const DEFAULT_TOP_K = 5;
const DEFAULT_MIN_SCORE = 0.2;

// ---------- skill loader ----------

function loadSkills() {
  const skills = [];
  for (const dir of fs.readdirSync(SKILLS_DIR)) {
    const file = path.join(SKILLS_DIR, dir, 'SKILL.md');
    if (!fs.existsSync(file)) continue;
    const src = fs.readFileSync(file, 'utf8');
    const m = src.match(/^---[ \t]*\r?\n([\s\S]*?)\r?\n---/);
    if (!m) continue;
    const name = (m[1].match(/^name:\s*(.+)$/m) || [])[1];
    const description = (m[1].match(/^description:\s*(.+)$/m) || [])[1];
    if (name && description) {
      skills.push({
        name: name.trim(),
        description: description.trim(),
        dir,
      });
    }
  }
  return skills;
}

// ---------- embedding API ----------

async function embed(text, apiKey, baseUrl, model) {
  const url = `${baseUrl.replace(/\/+$/, '')}/embeddings`;
  const res = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      input: text,
      model,
    }),
  });
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`Embedding API returned ${res.status}: ${body}`);
  }
  const data = await res.json();
  return data.data[0].embedding;
}

// ---------- cosine similarity ----------

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (!na || !nb) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

// ---------- embedding cache ----------

function loadCache() {
  if (!fs.existsSync(CACHE_FILE)) return null;
  try {
    return JSON.parse(fs.readFileSync(CACHE_FILE, 'utf8'));
  } catch {
    return null;
  }
}

function saveCache(data) {
  const dir = path.dirname(CACHE_FILE);
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(CACHE_FILE, JSON.stringify(data, null, 2) + '\n');
}

function needsUpdate(cache, skills) {
  if (!cache || !cache.embeddings) return true;
  const byName = Object.keys(cache.embeddings);
  if (byName.length !== skills.length) return true;
  for (const s of skills) {
    if (!cache.embeddings[s.name]) return true;
    if (cache.embeddings[s.name].description !== s.description) return true;
  }
  return false;
}

// ---------- update all embeddings ----------

async function updateEmbeddings(skills, apiKey, baseUrl, model) {
  const dims = model === 'text-embedding-3-small' ? 1536 : null;
  const entries = [];
  for (const s of skills) {
    const text = `Skill: ${s.name}\nDescription: ${s.description}`;
    process.stdout.write(`  Embedding "${s.name}" ... `);
    const vector = await embed(text, apiKey, baseUrl, model);
    if (dims && vector.length !== dims) {
      console.log(`warning: expected ${dims} dimensions, got ${vector.length}`);
    }
    console.log(`done (${vector.length} dims)`);
    entries.push({ name: s.name, description: s.description, vector });
  }
  const cache = {
    model,
    base_url: baseUrl,
    created: new Date().toISOString(),
    embeddings: Object.fromEntries(entries.map(e => [e.name, { description: e.description, vector: e.vector }])),
  };
  saveCache(cache);
  return cache;
}

// ---------- search ----------

function search(query, cache, topK, minScore) {
  const entries = Object.entries(cache.embeddings).map(([name, data]) => ({
    name,
    description: data.description,
    vector: data.vector,
  }));
  const qVec = query.vector;
  const scored = entries
    .map(e => ({ ...e, score: cosine(qVec, e.vector) }))
    .filter(e => e.score >= minScore)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
  return scored;
}

// ---------- main ----------

async function main() {
  const args = process.argv.slice(2);
  const apiKey = (() => {
    const idx = args.indexOf('--api-key');
    if (idx !== -1) { const v = args[idx + 1]; args.splice(idx, 2); return v; }
    return process.env.OPENAI_API_KEY;
  })();
  const baseUrl = (() => {
    const idx = args.indexOf('--base-url');
    if (idx !== -1) { const v = args[idx + 1]; args.splice(idx, 2); return v; }
    return process.env.OPENAI_BASE_URL || DEFAULT_BASE_URL;
  })();
  const model = (() => {
    const idx = args.indexOf('--model');
    if (idx !== -1) { const v = args[idx + 1]; args.splice(idx, 2); return v; }
    return DEFAULT_MODEL;
  })();
  const topK = (() => {
    const idx = args.indexOf('--top-k');
    if (idx !== -1) { const v = parseInt(args[idx + 1], 10); args.splice(idx, 2); return v || DEFAULT_TOP_K; }
    return DEFAULT_TOP_K;
  })();
  const minScore = (() => {
    const idx = args.indexOf('--min-score');
    if (idx !== -1) { const v = parseFloat(args[idx + 1]); args.splice(idx, 2); return isNaN(v) ? DEFAULT_MIN_SCORE : v; }
    return DEFAULT_MIN_SCORE;
  })();
  const updateOnly = args.includes('--update-embeddings');
  if (updateOnly) args.splice(args.indexOf('--update-embeddings'), 1);

  if (!apiKey && (updateOnly || args.length > 0)) {
    console.error('ERROR: OpenAI API key required. Set OPENAI_API_KEY env var or pass --api-key.');
    process.exit(1);
  }

  const skills = loadSkills();

  if (updateOnly) {
    console.log(`Updating embeddings for ${skills.length} skills using ${model}...\n`);
    await updateEmbeddings(skills, apiKey, baseUrl, model);
    console.log('\nEmbeddings cached at evals/embeddings.json');
    return;
  }

  const query = args.join(' ');
  if (!query) {
    console.error('Usage: node scripts/skill-search.js [--flags] "<your query>"');
    console.error('       node scripts/skill-search.js --update-embeddings');
    console.error('\nFlags:');
    console.error('  --api-key <key>       OpenAI API key (or OPENAI_API_KEY env var)');
    console.error('  --base-url <url>      API base URL (default: https://api.openai.com/v1)');
    console.error('  --model <name>        Embedding model (default: text-embedding-3-small)');
    console.error('  --top-k <n>           Results to show (default: 5)');
    console.error('  --min-score <float>   Minimum similarity (default: 0.2)');
    console.error('  --update-embeddings   Rebuild embedding cache');
    process.exit(1);
  }

  let cache = loadCache();
  if (!cache || needsUpdate(cache, skills)) {
    console.log('Embedding cache missing or outdated. Run --update-embeddings first.\n');
    const stale = cache ? ' (outdated)' : '';
    console.error(`No valid embedding cache found${stale}. Please run:`);
    console.error(`  node scripts/skill-search.js --update-embeddings`);
    process.exit(1);
  }

  console.log(`\n  Query: "${query}"`);
  console.log(`  Model: ${cache.model} (${cache.embeddings[Object.keys(cache.embeddings)[0]]?.vector?.length || '?'}-dim)\n`);

  const qVec = await embed(query, apiKey, baseUrl, cache.model || model);
  const results = search({ vector: qVec }, cache, topK, minScore);

  if (results.length === 0) {
    console.log('  No skills matched your query.');
    process.exit(1);
  }

  for (const r of results) {
    const bar = renderBar(r.score);
    console.log(`  ${bar}  ${r.name}`);
    console.log(`      score: ${(r.score * 100).toFixed(1)}%`);
    console.log(`      ${truncate(r.description, 120)}`);
    console.log();
  }
}

function renderBar(score) {
  const w = 20;
  const filled = Math.round(score * w);
  return '[' + '\u2588'.repeat(filled) + '\u2591'.repeat(w - filled) + ']';
}

function truncate(s, max) {
  if (s.length <= max) return s;
  return s.slice(0, max - 3) + '...';
}

main().catch(err => {
  console.error(`ERROR: ${err.message}`);
  process.exit(1);
});
