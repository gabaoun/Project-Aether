import { useEffect, useRef, useState } from 'react'
import AskForm from './components/AskForm.jsx'
import Documents from './components/Documents.jsx'
import Reply, { Answer, formatSeconds } from './components/Reply.jsx'
import Route from './components/Route.jsx'
import { useAetherQuery } from './hooks/useAetherQuery.js'
import { DOCUMENTS, EXAMPLES, FACTS, REPO } from './content.js'

export default function App() {
  const [question, setQuestion] = useState('')
  const [openFile, setOpenFile] = useState(DOCUMENTS[0].file)
  const { ask, cancel, current, earlier } = useAetherQuery()
  const column = useRef(null)
  const panel = useRef(null)
  const status = current?.status ?? 'idle'
  const used = status === 'done' ? current.sources : []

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

  function showDocument(file) {
    setOpenFile(file)
    const pane = panel.current.querySelector('.pane')
    pane.focus({ preventScroll: true })
    // Side by side the panel is already on screen; stacked, it is further down.
    if (getComputedStyle(panel.current).position !== 'sticky') panel.current.scrollIntoView({ block: 'start' })
  }

  // Bring the reply into view when it opens off screen.
  useEffect(() => {
    if (!current?.id) return
    const { top } = column.current.querySelector('.reply').getBoundingClientRect()
    if (top >= 0 && top < window.innerHeight * 0.7) return
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    column.current.scrollIntoView({ block: 'start', behavior: calm ? 'auto' : 'smooth' })
  }, [current?.id])

  // Open the first document behind a new answer.
  useEffect(() => {
    const first = used.find((file) => DOCUMENTS.some((d) => d.file === file))
    if (first) setOpenFile(first)
  }, [current?.id, status])

  const suggestions = EXAMPLES.filter((q) => q !== current?.question && !earlier.some((e) => e.question === q))

  return (
    <>
      <header className="top">
        <div className="frame">
          <svg viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <rect x="1" y="1" width="14" height="14" stroke="currentColor" strokeWidth="1.5" />
            <rect x="4" y="4" width="4" height="4" fill="currentColor" />
            <rect className="mark-dot" x="9" y="9" width="3" height="3" />
          </svg>
          <span className="owner">gabriel penha</span>
          <span className="repo">Project-Aether</span>
          <nav aria-label="Project links">
            <a href={REPO} target="_blank" rel="noopener noreferrer">GitHub</a>
            <a href="/docs" target="_blank" rel="noopener noreferrer">/docs</a>
          </nav>
        </div>
      </header>

      <main>
        <div className="frame desk">
          <div className="column" ref={column}>
            <h1>Ask about Gabriel Penha</h1>
            <AskForm asked={Boolean(current)} value={question} onChange={setQuestion} onSubmit={handleAsk} loading={status === 'loading'} />
            <dl className="facts">
              {FACTS.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
            </dl>

            {current && (
              <Reply entry={current} onCancel={handleCancel} onRetry={() => handleAsk(current.question)} onOpen={showDocument} />
            )}
            <p className="visually-hidden" role="status">{status === 'done' ? 'Answer ready.' : ''}</p>

            {earlier.length > 0 && (
              <section className="earlier" aria-label="Earlier questions">
                {earlier.map((entry) => (
                  <details key={entry.id}>
                    <summary><span>{entry.question}</span><span className="took">{entry.fromCache ? 'saved answer' : formatSeconds(entry.seconds)}</span></summary>
                    <Answer entry={entry} onOpen={showDocument} copy />
                  </details>
                ))}
              </section>
            )}

            {status !== 'loading' && suggestions.length > 0 && (
              <section className="examples">
                <h2>Ask an example</h2>
                <ul>
                  {suggestions.map((q) => (
                    <li key={q}>
                      <button type="button" onClick={() => handleAsk(q)}>
                        {q}
                        <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="M2 8h11M9 4l4 4-4 4" /></svg>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            )}
          </div>

          <Documents panelRef={panel} open={openFile} onOpen={setOpenFile} used={used} />
        </div>
        <Route />
      </main>
    </>
  )
}
