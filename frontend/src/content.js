// Facts shown on the page. Each one mirrors the backend code; update this file
// when that changes. The documents are read from portfolio/ at build time, so
// rebuild when they change.

export const REPO = 'https://github.com/gabaoun/Project-Aether'
const BLOB = `${REPO}/blob/main`

const files = import.meta.glob('../../portfolio/*.md', { query: '?raw', import: 'default', eager: true })

export const DOCUMENTS = Object.keys(files).sort().map((path) => ({
  file: path.split('/').pop(),
  lines: files[path].trimEnd().split(/\r?\n/),
}))

export const documentUrl = (file) => `${BLOB}/portfolio/${file}`

export const EXAMPLES = [
  'What did Gabriel build at ZWIM?',
  'What AI and RAG projects has Gabriel built?',
  'What C++ experience does Gabriel have?',
  'How does Project Aether search its documents?',
]

export const FACTS = [
  ['limit', '10 a minute per IP'],
  ['same question', 'saved for 1 hour'],
  ['cold start', 'about a minute'],
]

export const STEPS = [
  {
    title: 'Look for a saved answer',
    text: 'The exact same question within the hour gets the same answer back. The cache lives in memory and empties when the server restarts.',
    source: 'src/services/cache.py',
  },
  {
    title: 'Draft a passage to search with',
    text: 'A model writes the passage that would answer the question (HyDE). It is only used for the search.',
    source: 'src/pipeline/retrieval.py',
  },
  {
    title: 'Find the closest passages',
    text: 'Gemini embeddings and cosine similarity, in memory. At most five passages go forward, two per document. If embeddings are down, all the documents do.',
    source: 'src/services/local_index.py',
  },
  {
    title: 'Check that they fit',
    text: 'A model decides whether the passages can answer the question. If not, it rewrites the search once and looks again.',
    source: 'src/pipeline/retrieval.py',
  },
  {
    title: 'Write the answer',
    text: 'Gemini writes from those passages and is told to add nothing else. If Gemini fails, Groq takes over.',
    source: 'src/services/llm.py',
  },
]

export const codeUrl = (path) => `${BLOB}/${path}`
