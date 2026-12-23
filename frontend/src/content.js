// Facts shown on the page. Each one mirrors the backend code or portfolio/;
// update this file when those change.

export const REPO = 'https://github.com/gabaoun/Project-Aether'
const BLOB = `${REPO}/blob/main`

export const DOCUMENTS = [
  { file: '01_about.md', title: 'Profile and availability' },
  { file: '02_experience.md', title: 'Professional experience' },
  { file: '03_project_aether.md', title: 'Project Aether' },
  { file: '04_projects.md', title: 'Other projects and open source' },
  { file: '05_skills.md', title: 'Technical skills' },
  { file: '06_education.md', title: 'Education and certifications' },
]

export const documentUrl = (file) => `${BLOB}/portfolio/${file}`

export const EXAMPLES = [
  'What did Gabriel build at ZWIM?',
  'What AI and RAG projects has Gabriel built?',
  'What C++ experience does Gabriel have?',
  'How does Project Aether search its documents?',
]

export const STEPS = [
  {
    id: 'cache',
    name: 'Cache',
    title: 'Look for a saved answer',
    text: 'If the exact same question was answered in the last hour, that answer goes straight back. The cache lives in memory and empties when the server restarts.',
    source: 'src/services/cache.py',
  },
  {
    id: 'rewrite',
    name: 'Rewrite',
    title: 'Imagine a good answer',
    text: 'A model drafts the passage that would answer the question. The draft only helps the search, and you never see it. The technique is called HyDE.',
    source: 'src/pipeline/retrieval.py',
  },
  {
    id: 'search',
    name: 'Search',
    title: 'Find the closest passages',
    text: 'Gemini embeddings turn the text into vectors, and cosine similarity ranks the passages. At most five go forward, two per document. There is no vector database.',
    source: 'src/services/local_index.py',
  },
  {
    id: 'check',
    name: 'Check',
    title: 'Check that they fit',
    text: 'A model decides whether the passages can answer the question. If they cannot, it rewrites the search once and looks again.',
    source: 'src/pipeline/retrieval.py',
  },
  {
    id: 'answer',
    name: 'Answer',
    title: 'Write the answer',
    text: 'Gemini writes from those passages and is told not to add anything else. If Gemini fails, Groq takes over.',
    source: 'src/services/llm.py',
  },
]

export const codeUrl = (path) => `${BLOB}/${path}`
