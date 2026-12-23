import { useEffect, useRef, useState } from 'react'
import AnswerText from './AnswerText.jsx'
import FloorPlan from './FloorPlan.jsx'
import { DOCUMENTS, documentUrl } from '../content.js'

function useElapsed(startedAt) {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  return Math.max(0, Math.floor((now - startedAt) / 1000))
}

function Loading({ entry, onCancel }) {
  const elapsed = useElapsed(entry.startedAt)
  const asleep = !entry.awake && elapsed >= 3
  let title = 'Finding the answer'
  let text = 'Your question takes this route. Most of the wait is the models writing and checking.'
  if (asleep) {
    title = 'Waking the server'
    text = 'The demo runs on free hosting that sleeps when nobody is using it. Waking up can take a minute. Your question is already in line.'
  } else if (elapsed >= 25) {
    text = 'This one is slower than usual. The server is up and still working on it.'
  }
  return (
    <div className="loading">
      <div className="loading-copy">
        <div role="status">
          <p className="state-title">{title}</p>
          <p>{text}</p>
        </div>
        <p className="loading-foot">
          <span className="timer">{elapsed} s</span>
          <button type="button" className="text-button" onClick={onCancel}>Cancel</button>
        </p>
      </div>
      <FloorPlan moving={!asleep} />
    </div>
  )
}

function CopyButton({ text }) {
  const [label, setLabel] = useState('Copy answer')
  const timer = useRef()
  useEffect(() => () => clearTimeout(timer.current), [])

  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setLabel('Copied')
    } catch {
      setLabel('Copy failed')
    }
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setLabel('Copy answer'), 2000)
  }

  return <button type="button" className="text-button" onClick={copy} aria-live="polite">{label}</button>
}

function Sources({ entry }) {
  if (entry.sources.length === 0) {
    return entry.fromCache
      ? <p className="no-sources">Saved answers come back without their list of sources.</p>
      : null
  }
  return (
    <div className="sources">
      <h3>Sources</h3>
      <ul>
        {entry.sources.map((file) => {
          const doc = DOCUMENTS.find((d) => d.file === file)
          return (
            <li key={file}>
              {doc
                ? <a href={documentUrl(file)} target="_blank" rel="noopener noreferrer">{doc.title}</a>
                : file}
            </li>
          )
        })}
      </ul>
    </div>
  )
}

export function Answer({ entry }) {
  return (
    <div className="answer">
      <AnswerText text={entry.answer} />
      <Sources entry={entry} />
      <p className="answer-foot">
        <span>
          {entry.fromCache ? 'Saved answer' : `Written in ${entry.seconds < 10 ? entry.seconds.toFixed(1) : Math.round(entry.seconds)} s`}
        </span>
        <CopyButton text={entry.answer} />
      </p>
    </div>
  )
}

export default function Reply({ entry, onCancel, onRetry }) {
  return (
    <section className="reply" aria-label="Answer" aria-busy={entry.status === 'loading'}>
      <h2 className="reply-question">{entry.question}</h2>
      {entry.status === 'loading' && <Loading key={entry.id} entry={entry} onCancel={onCancel} />}
      {entry.status === 'error' && (
        <div className="error" role="alert">
          <p className="state-title">{entry.error.title}</p>
          <p>{entry.error.message}</p>
          <button type="button" className="button" onClick={onRetry}>Try again</button>
        </div>
      )}
      {entry.status === 'done' && <Answer entry={entry} />}
    </section>
  )
}
