import { useEffect, useRef, useState } from 'react'
import AskForm from './components/AskForm.jsx'
import Documents from './components/Documents.jsx'
import HowItWorks from './components/HowItWorks.jsx'
import Reply, { Answer } from './components/Reply.jsx'
import { useAetherQuery } from './hooks/useAetherQuery.js'
import { EXAMPLES, REPO } from './content.js'

export default function App() {
  const [question, setQuestion] = useState('')
  const { ask, cancel, current, earlier } = useAetherQuery()
  const label = useRef(null)
  const status = current?.status ?? 'idle'

  function handleAsk(text) {
    const trimmed = text.trim()
    if (!trimmed) return
    setQuestion('')
    ask(trimmed)
  }

  function handleCancel() {
    setQuestion((typed) => typed || current.question)
    cancel()
    document.getElementById('question')?.focus()
  }

  // Bring the reply into view when it opens off screen.
  useEffect(() => {
    if (!current?.id) return
    const { top } = label.current.querySelector('.reply').getBoundingClientRect()
    if (top >= 0 && top < window.innerHeight * 0.7) return
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    label.current.scrollIntoView({ block: 'start', behavior: calm ? 'auto' : 'smooth' })
  }, [current?.id])

  const suggestions = EXAMPLES.filter((q) => q !== current?.question && !earlier.some((e) => e.question === q))

  return (
    <>
      <div className={`wall wall-${status}`}>
        <header className="top">
          <a className="wordmark" href="./">Project Aether</a>
          <nav aria-label="Project links">
            <a href="#how">How it works</a>
            <a href={REPO} target="_blank" rel="noopener noreferrer">GitHub</a>
            <a href="/docs" target="_blank" rel="noopener noreferrer">API docs</a>
          </nav>
        </header>

        <main className="room">
          <div className="intro">
            <h1>Ask about Gabriel Penha</h1>
            <p>
              Gabriel is a backend developer working with Python, FastAPI and AI.
              Aether, built by Gabriel, answers from six documents and shows
              which ones it read.
            </p>
          </div>

          <div className="label" ref={label}>
            <AskForm asked={Boolean(current)} value={question} onChange={setQuestion} onSubmit={handleAsk} loading={status === 'loading'} />

            {current && <Reply entry={current} onCancel={handleCancel} onRetry={() => handleAsk(current.question)} />}
            <p className="visually-hidden" role="status">{status === 'done' ? 'Answer ready.' : ''}</p>

            {status !== 'loading' && suggestions.length > 0 && (
              <div className="examples">
                <h2>{current ? 'Ask something else' : 'Or start with one of these'}</h2>
                <ul>
                  {suggestions.map((q) => (
                    <li key={q}>
                      <button type="button" onClick={() => handleAsk(q)}>
                        {q}
                        <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10h12M11 5l5 5-5 5" /></svg>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {earlier.length > 0 && (
              <div className="earlier">
                <h2>Earlier questions</h2>
                {earlier.map((entry) => (
                  <details key={entry.id}>
                    <summary>{entry.question}</summary>
                    <Answer entry={entry} />
                  </details>
                ))}
              </div>
            )}
          </div>

          <Documents used={status === 'done' ? current.sources : []} />
        </main>
      </div>

      <HowItWorks />

      <footer className="foot">
        <span>Project Aether by Gabriel Penha</span>
        <span>Apache 2.0</span>
      </footer>
    </>
  )
}
