import fs from 'node:fs/promises';
import path from 'node:path';

const SLUG_RE = /^[a-z0-9][a-z0-9-_]*$/;

function parseQuickFrontmatter(raw) {
  const m = raw.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  if (!m) return {};
  const fm = {};
  for (const line of m[1].split(/\r?\n/)) {
    const kv = line.match(/^([a-zA-Z0-9_-]+):\s*(.*)$/);
    if (!kv) continue;
    const [, key, val] = kv;
    const trimmed = val.trim().replace(/^['"]|['"]$/g, '');
    if (trimmed === 'true') fm[key] = true;
    else if (trimmed === 'false') fm[key] = false;
    else fm[key] = trimmed;
  }
  return fm;
}

async function readBody(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
}

function sendJson(res, status, data) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.end(JSON.stringify(data));
}

function makeTemplate({ title, kind = 'note', outcome = 'mixed' }) {
  const today = new Date().toISOString().slice(0, 10);
  return `---
title: ${title}
subtitle: Short one-line summary of the experiment and takeaway.
date: ${today}
kind: ${kind}
outcome: ${outcome}
abstract: >-
  Brief summary of the hypothesis, setup, and what we actually learned.
draft: true
---

import Figure from '../../components/Figure.astro';
import Sidenote from '../../components/Sidenote.astro';

## Hypothesis

What we expected to happen and why.

## Setup

Minimal details needed to understand or reproduce the run.

## Results

The numbers and what surprised us.

## Takeaway

What we learned and when this would be worth revisiting.
`;
}

/**
 * Dev-only Astro integration that mounts:
 *  - `/studio` split-pane live MDX editor
 *  - `/__lab-studio/*` local file read/write API
 *
 * Completely inactive during `astro build` so GitHub Pages output remains 100% static.
 */
export function labStudioIntegration() {
  return {
    name: 'lab-studio-dev',
    hooks: {
      'astro:config:setup'({ command, injectRoute, updateConfig }) {
        if (command !== 'dev') return;

        injectRoute({
          pattern: '/studio',
          entrypoint: './src/studio/StudioPage.astro',
        });

        updateConfig({
          vite: {
            plugins: [
              {
                name: 'lab-studio-api',
                configureServer(server) {
                  const papersDir = path.resolve(server.config.root, 'src/content/papers');

                  server.middlewares.use(async (req, res, next) => {
                    if (!req.url || !req.url.startsWith('/__lab-studio/')) {
                      return next();
                    }

                    const url = new URL(req.url, 'http://localhost');

                    try {
                      if (req.method === 'GET' && url.pathname === '/__lab-studio/papers') {
                        const entries = await fs.readdir(papersDir);
                        const papers = [];
                        for (const file of entries) {
                          if (!file.endsWith('.mdx')) continue;
                          const slug = file.slice(0, -4);
                          const raw = await fs.readFile(path.join(papersDir, file), 'utf8');
                          const fm = parseQuickFrontmatter(raw);
                          papers.push({
                            slug,
                            title: fm.title || slug,
                            date: fm.date || '',
                            draft: Boolean(fm.draft),
                            kind: fm.kind || 'writeup',
                            outcome: fm.outcome || '',
                          });
                        }
                        papers.sort((a, b) => String(b.date).localeCompare(String(a.date)));
                        return sendJson(res, 200, { papers });
                      }

                      if (req.method === 'GET' && url.pathname === '/__lab-studio/paper') {
                        const slug = url.searchParams.get('slug') || '';
                        if (!SLUG_RE.test(slug)) {
                          return sendJson(res, 400, { error: 'Invalid slug' });
                        }
                        const filePath = path.join(papersDir, `${slug}.mdx`);
                        const content = await fs.readFile(filePath, 'utf8');
                        return sendJson(res, 200, { slug, content });
                      }

                      if (req.method === 'POST' && url.pathname === '/__lab-studio/paper') {
                        const { slug, content } = await readBody(req);
                        if (!slug || !SLUG_RE.test(slug) || typeof content !== 'string') {
                          return sendJson(res, 400, { error: 'Invalid payload' });
                        }
                        const filePath = path.join(papersDir, `${slug}.mdx`);
                        await fs.writeFile(filePath, content, 'utf8');
                        return sendJson(res, 200, { ok: true, slug, savedAt: Date.now() });
                      }

                      if (req.method === 'POST' && url.pathname === '/__lab-studio/new') {
                        const { slug, title, kind, outcome } = await readBody(req);
                        const cleanSlug = String(slug || '')
                          .toLowerCase()
                          .trim()
                          .replace(/[^a-z0-9-_]+/g, '-')
                          .replace(/^-+|-+$/g, '');
                        if (!SLUG_RE.test(cleanSlug)) {
                          return sendJson(res, 400, { error: 'Slug must use lowercase letters, numbers, or hyphens.' });
                        }
                        const filePath = path.join(papersDir, `${cleanSlug}.mdx`);
                        try {
                          await fs.access(filePath);
                          return sendJson(res, 409, { error: `Post "${cleanSlug}" already exists.` });
                        } catch {
                          // Does not exist yet; proceed.
                        }
                        const content = makeTemplate({
                          title: String(title || cleanSlug).trim(),
                          kind: kind || 'note',
                          outcome: outcome || 'mixed',
                        });
                        await fs.writeFile(filePath, content, 'utf8');
                        return sendJson(res, 201, { slug: cleanSlug, content });
                      }

                      return sendJson(res, 404, { error: 'Not found' });
                    } catch (err) {
                      return sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
                    }
                  });
                },
              },
            ],
          },
        });
      },
    },
  };
}
