import { useCallback, useEffect, useRef, useState } from 'react';

interface PaperMeta {
  slug: string;
  title: string;
  date: string;
  draft: boolean;
  kind: string;
  outcome: string;
}

type SaveState = 'idle' | 'dirty' | 'saving' | 'saved' | 'error';

const SNIPPETS: { label: string; text: string }[] = [
  {
    label: '+ Figure',
    text: `\n<Figure width="wide">\n  {/* Visualization component here */}\n  <Fragment slot="caption">\n    Caption describing what the figure shows.\n  </Fragment>\n</Figure>\n`,
  },
  {
    label: '+ Sidenote',
    text: `<Sidenote>Margin note goes here.</Sidenote>`,
  },
  {
    label: '+ Equation',
    text: `\n$$\n\\text{Attn}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^\\top}{\\sqrt{d}}\\right)V\n$$\n`,
  },
];

function toggleDraftInFrontmatter(source: string): { next: string; isDraft: boolean } {
  const fmMatch = source.match(/^(---\r?\n)([\s\S]*?)(\r?\n---)/);
  if (!fmMatch) return { next: source, isDraft: false };
  const [, open, body, close] = fmMatch;
  const rest = source.slice(fmMatch[0].length);

  if (/^draft:\s*true\s*$/m.test(body)) {
    return { next: `${open}${body.replace(/^draft:\s*true\s*$/m, 'draft: false')}${close}${rest}`, isDraft: false };
  }
  if (/^draft:\s*false\s*$/m.test(body)) {
    return { next: `${open}${body.replace(/^draft:\s*false\s*$/m, 'draft: true')}${close}${rest}`, isDraft: true };
  }
  return { next: `${open}${body}\ndraft: true${close}${rest}`, isDraft: true };
}

function readDraftFlag(source: string): boolean {
  const fmMatch = source.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  if (!fmMatch) return false;
  return /^draft:\s*true\s*$/m.test(fmMatch[1]);
}

export default function StudioApp() {
  const [papers, setPapers] = useState<PaperMeta[]>([]);
  const [slug, setSlug] = useState<string>('');
  const [content, setContent] = useState<string>('');
  const [saveState, setSaveState] = useState<SaveState>('idle');
  const [errorMsg, setErrorMsg] = useState<string>('');
  const [autoSave, setAutoSave] = useState<boolean>(() => {
    const stored = localStorage.getItem('lab-studio-autosave');
    return stored === null ? false : stored === 'true';
  });
  const [viewport, setViewport] = useState<'desktop' | 'mobile'>(() => {
    const stored = localStorage.getItem('lab-studio-viewport');
    return stored === 'mobile' ? 'mobile' : 'desktop';
  });
  const [splitPct, setSplitPct] = useState<number>(() => {
    const stored = Number(localStorage.getItem('lab-studio-split'));
    return Number.isFinite(stored) && stored >= 28 && stored <= 72 ? stored : 46;
  });
  const [showNew, setShowNew] = useState<boolean>(false);
  const [newTitle, setNewTitle] = useState<string>('');
  const [newSlug, setNewSlug] = useState<string>('');
  const [newKind, setNewKind] = useState<'note' | 'writeup'>('note');
  const [newOutcome, setNewOutcome] = useState<'positive' | 'negative' | 'mixed' | 'rediscovered'>('negative');
  const [previewKey, setPreviewKey] = useState<number>(0);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const debounceRef = useRef<number | null>(null);
  const draggingRef = useRef<boolean>(false);

  const loadPapers = useCallback(async (preferredSlug?: string) => {
    const res = await fetch('/__lab-studio/papers');
    const data = await res.json();
    const list: PaperMeta[] = data.papers || [];
    setPapers(list);
    const params = new URLSearchParams(window.location.search);
    const fromUrl = params.get('slug');
    const chosen =
      preferredSlug ||
      (fromUrl && list.some((p) => p.slug === fromUrl) ? fromUrl : '') ||
      list[0]?.slug ||
      '';
    if (chosen) setSlug(chosen);
  }, []);

  useEffect(() => {
    localStorage.setItem('lab-studio-autosave', String(autoSave));
  }, [autoSave]);

  useEffect(() => {
    localStorage.setItem('lab-studio-viewport', viewport);
  }, [viewport]);

  useEffect(() => {
    localStorage.setItem('lab-studio-split', String(Math.round(splitPct)));
  }, [splitPct]);

  useEffect(() => {
    loadPapers();
  }, [loadPapers]);

  useEffect(() => {
    if (!slug) return;
    const url = new URL(window.location.href);
    url.searchParams.set('slug', slug);
    window.history.replaceState({}, '', url);

    let cancelled = false;
    fetch(`/__lab-studio/paper?slug=${encodeURIComponent(slug)}`)
      .then((r) => r.json())
      .then((data) => {
        if (cancelled) return;
        setContent(data.content ?? '');
        setSaveState('saved');
        setErrorMsg('');
      })
      .catch((err) => {
        if (cancelled) return;
        setSaveState('error');
        setErrorMsg(String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [slug]);

  const saveNow = useCallback(
    async (textToSave: string, targetSlug = slug) => {
      if (!targetSlug) return;
      setSaveState('saving');
      setErrorMsg('');
      try {
        const res = await fetch('/__lab-studio/paper', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ slug: targetSlug, content: textToSave }),
        });
        if (!res.ok) {
          const d = await res.json().catch(() => ({}));
          throw new Error(d.error || `HTTP ${res.status}`);
        }
        setSaveState('saved');
        // Refresh paper list metadata (title / draft status)
        const listRes = await fetch('/__lab-studio/papers');
        const listData = await listRes.json();
        setPapers(listData.papers || []);
      } catch (err) {
        setSaveState('error');
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    },
    [slug],
  );

  const handleChange = (next: string) => {
    setContent(next);
    setSaveState('dirty');
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    if (autoSave) {
      debounceRef.current = window.setTimeout(() => {
        saveNow(next);
      }, 600);
    }
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
        e.preventDefault();
        if (debounceRef.current) window.clearTimeout(debounceRef.current);
        saveNow(content);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [content, saveNow]);

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!draggingRef.current) return;
      const pct = (e.clientX / window.innerWidth) * 100;
      setSplitPct(Math.max(28, Math.min(72, pct)));
    };
    const onUp = () => {
      draggingRef.current = false;
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, []);

  const insertSnippet = (snippet: string) => {
    const el = textareaRef.current;
    if (!el) return;
    const start = el.selectionStart;
    const end = el.selectionEnd;
    const next = content.slice(0, start) + snippet + content.slice(end);
    handleChange(next);
    requestAnimationFrame(() => {
      el.focus();
      el.selectionStart = el.selectionEnd = start + snippet.length;
    });
  };

  const handleKeyDownTextarea = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Tab') {
      e.preventDefault();
      insertSnippet('  ');
    }
  };

  const handleToggleDraft = () => {
    const { next } = toggleDraftInFrontmatter(content);
    setContent(next);
    saveNow(next);
  };

  const handleCreatePost = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg('');
    const derivedSlug =
      newSlug.trim() ||
      newTitle
        .toLowerCase()
        .trim()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '');
    if (!derivedSlug) {
      setErrorMsg('Enter a title or slug.');
      return;
    }
    const res = await fetch('/__lab-studio/new', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        slug: derivedSlug,
        title: newTitle.trim() || derivedSlug,
        kind: newKind,
        outcome: newOutcome,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      setErrorMsg(data.error || 'Could not create post');
      return;
    }
    setShowNew(false);
    setNewTitle('');
    setNewSlug('');
    await loadPapers(data.slug);
    setContent(data.content);
    setSaveState('saved');
  };

  const isDraft = readDraftFlag(content);
  const statusLabel =
    saveState === 'saving'
      ? 'Saving...'
      : saveState === 'dirty'
        ? 'Unsaved'
        : saveState === 'error'
          ? `Error: ${errorMsg}`
          : 'Saved';

  return (
    <div className="studio-shell">
      <header className="studio-bar">
        <div className="studio-bar-group">
          <a href="/" className="studio-brand">
            Lab Studio
          </a>
          <select
            aria-label="Select post"
            className="studio-select"
            value={slug}
            onChange={(e) => setSlug(e.target.value)}
          >
            {papers.map((p) => (
              <option key={p.slug} value={p.slug}>
                {p.title} {p.draft ? '(draft)' : ''}
              </option>
            ))}
          </select>
          <button type="button" className="studio-btn" onClick={() => setShowNew((v) => !v)}>
            {showNew ? 'Cancel' : 'New post'}
          </button>
        </div>

        <div className="studio-bar-group">
          <span className={`studio-status studio-status--${saveState}`}>{statusLabel}</span>
          <label className="studio-check">
            <input type="checkbox" checked={autoSave} onChange={(e) => setAutoSave(e.target.checked)} />
            Auto-save
          </label>
          <button type="button" className="studio-btn" onClick={handleToggleDraft}>
            {isDraft ? 'Status: Draft' : 'Status: Live'}
          </button>
          <div className="segmented" role="group" aria-label="Preview viewport">
            <button
              type="button"
              aria-pressed={viewport === 'desktop'}
              onClick={() => setViewport('desktop')}
            >
              Desktop
            </button>
            <button
              type="button"
              aria-pressed={viewport === 'mobile'}
              onClick={() => setViewport('mobile')}
            >
              Mobile
            </button>
          </div>
          <button
            type="button"
            className="studio-btn"
            onClick={() => setPreviewKey((k) => k + 1)}
            title="Reload preview frame"
          >
            Reload
          </button>
          {slug && (
            <a className="studio-link" href={`/papers/${slug}/`} target="_blank" rel="noreferrer">
              Open page ↗
            </a>
          )}
        </div>
      </header>

      {showNew && (
        <form className="studio-new-bar" onSubmit={handleCreatePost}>
          <input
            type="text"
            placeholder="Post title"
            value={newTitle}
            onChange={(e) => setNewTitle(e.target.value)}
            required
          />
          <input
            type="text"
            placeholder="slug (optional)"
            value={newSlug}
            onChange={(e) => setNewSlug(e.target.value)}
          />
          <select value={newKind} onChange={(e) => setNewKind(e.target.value as 'note' | 'writeup')}>
            <option value="note">Lab note</option>
            <option value="writeup">Writeup</option>
          </select>
          <select
            value={newOutcome}
            onChange={(e) =>
              setNewOutcome(e.target.value as 'positive' | 'negative' | 'mixed' | 'rediscovered')
            }
          >
            <option value="positive">Positive result</option>
            <option value="negative">Negative result</option>
            <option value="mixed">Mixed result</option>
            <option value="rediscovered">Independent reproduction</option>
          </select>
          <button type="submit" className="studio-btn studio-btn--primary">
            Create draft
          </button>
        </form>
      )}

      <div className="studio-split">
        <section className="studio-editor" style={{ width: `${splitPct}%` }}>
          <div className="studio-toolbar">
            <span className="studio-file">src/content/papers/{slug}.mdx</span>
            <div className="studio-snippets">
              {SNIPPETS.map((s) => (
                <button key={s.label} type="button" className="studio-snippet-btn" onClick={() => insertSnippet(s.text)}>
                  {s.label}
                </button>
              ))}
              {!autoSave && (
                <button
                  type="button"
                  className="studio-btn studio-btn--primary"
                  onClick={() => saveNow(content)}
                >
                  Save (⌘S)
                </button>
              )}
            </div>
          </div>
          <textarea
            ref={textareaRef}
            className="studio-textarea"
            value={content}
            onChange={(e) => handleChange(e.target.value)}
            onKeyDown={handleKeyDownTextarea}
            spellCheck={false}
            aria-label="MDX source editor"
          />
        </section>

        <div
          className="studio-divider"
          role="separator"
          aria-orientation="vertical"
          onMouseDown={() => {
            draggingRef.current = true;
            document.body.style.cursor = 'col-resize';
            document.body.style.userSelect = 'none';
          }}
        />

        <section className="studio-preview" style={{ width: `${100 - splitPct}%` }}>
          {slug ? (
            <div className={`studio-frame-wrap studio-frame-wrap--${viewport}`}>
              <iframe
                key={`${slug}-${previewKey}`}
                title="Live post preview"
                src={`/papers/${slug}/`}
                className="studio-iframe"
              />
            </div>
          ) : (
            <div className="studio-empty">Select or create a post to begin editing.</div>
          )}
        </section>
      </div>
    </div>
  );
}
